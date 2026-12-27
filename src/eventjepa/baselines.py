"""Baselines. Each returns test metrics; all use the labelled subset of ``probe``.

The random frozen encoder is a freshly initialised ``Encoder`` passed to
``train.embed`` and ``probe.linear_probe``; see ``pipeline.py``.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from torch import nn

from .data import EncodedCase, collate, outcomes
from .metrics import evaluate, selection_score
from .probe import labelled_subset
from .train import batches, embed


def majority(y_train, y_test, fraction: float, seed: int) -> dict[str, float]:
    """Predict the labelled base rate for every case (AUC 0.5 by construction)."""
    rate = y_train[labelled_subset(y_train, fraction, seed)].mean()
    return evaluate(y_test, np.full(len(y_test), rate))


def supervised_transformer(
    encoder,
    train: list[EncodedCase],
    val: list[EncodedCase],
    test: list[EncodedCase],
    fraction: float,
    seed: int,
    device: str = "cpu",
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> dict[str, float]:
    """Train the encoder and a linear head from scratch on the labelled prefixes.

    The epoch with the best validation AUC is kept.
    """
    y = outcomes(train)
    cases = [train[i] for i in labelled_subset(y, fraction, seed)]
    head = nn.Linear(encoder.width, 1).to(device)
    encoder.to(device)
    optimiser = torch.optim.AdamW(
        [*encoder.parameters(), *head.parameters()], lr=lr, weight_decay=weight_decay
    )
    rng = np.random.default_rng(seed)

    def predict(split):
        z = embed(encoder, split, device)
        with torch.no_grad():
            return torch.sigmoid(head(z.to(device))).squeeze(1).cpu().numpy()

    best_score, best_state = None, None
    for _ in range(epochs):
        encoder.train()
        for idx in batches(len(cases), batch_size, rng):
            chosen = [cases[i] for i in idx]
            batch = collate(chosen, device, encoder.max_len)
            z = encoder(batch)[torch.arange(len(idx), device=device), batch["lengths"] - 1]
            labels = torch.tensor(outcomes(chosen), dtype=torch.float32, device=device)
            loss = nn.functional.binary_cross_entropy_with_logits(head(z).squeeze(1), labels)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        score = selection_score(outcomes(val), predict(val))
        if best_score is None or score > best_score:
            best_score = score
            best_state = copy.deepcopy((encoder.state_dict(), head.state_dict()))
    encoder.load_state_dict(best_state[0])
    head.load_state_dict(best_state[1])
    return evaluate(outcomes(test), predict(test))


def aggregate_features(cases: list[EncodedCase], n_activities: int, n_resources: int) -> np.ndarray:
    """Activity counts, resource counts, last activity (one-hot), length, and the mean and
    maximum gap and the elapsed time (all on the standardised log scale)."""
    rows = []
    for c in cases:
        last = np.zeros(n_activities)
        last[c.activity[-1]] = 1
        rows.append(
            np.concatenate(
                [
                    np.bincount(c.activity, minlength=n_activities),
                    np.bincount(c.resource, minlength=n_resources),
                    last,
                    [len(c), c.times[:, 0].mean(), c.times[:, 0].max(), c.times[-1, 1]],
                ]
            )
        )
    return np.stack(rows)


def gradient_boosting(
    train, val, test, fraction: float, seed: int, n_activities: int, n_resources: int,
    max_iter: int = 100, learning_rates=(0.03, 0.1), min_samples_leaf=(5, 20),
) -> dict[str, float]:
    """scikit-learn histogram gradient boosting; a small grid is chosen on validation AUC."""
    x, x_val, x_test = (aggregate_features(s, n_activities, n_resources) for s in (train, val, test))
    y, y_val = outcomes(train), outcomes(val)
    idx = labelled_subset(y, fraction, seed)
    best, best_score = None, None
    for lr in learning_rates:
        for leaf in min_samples_leaf:
            model = HistGradientBoostingClassifier(
                learning_rate=lr, min_samples_leaf=leaf, max_iter=max_iter,
                early_stopping=False, random_state=seed,
            ).fit(x[idx], y[idx])
            score = selection_score(y_val, model.predict_proba(x_val)[:, 1])
            if best is None or score > best_score:
                best, best_score = model, score
    return evaluate(outcomes(test), best.predict_proba(x_test)[:, 1])
