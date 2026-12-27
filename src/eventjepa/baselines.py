"""Baselines. Each returns test metrics; all use the labelled subset of ``probe``.

The random frozen encoder is a freshly initialised ``Encoder`` passed to
``train.embed`` and ``probe.linear_probe``; see ``pipeline.py``.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from torch import nn

from .data import EncodedCase, collate, outcomes
from .metrics import evaluate, selection_score
from .probe import _output, fit_probe, labelled_subset, validation_subset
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

    The epoch with the best AUC on the allowed validation labels is kept.
    """
    val = [val[i] for i in validation_subset(outcomes(val), fraction, seed)]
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
    """scikit-learn histogram gradient boosting; a small grid is chosen on the AUC of the
    allowed validation labels."""
    val = [val[i] for i in validation_subset(outcomes(val), fraction, seed)]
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


# --------------------------------------------------------------------------------------
# Prefix-level baselines (event-log study): one row per prefix
# --------------------------------------------------------------------------------------


def constant(y, kind: str) -> float:
    """Best constant: base rate, most frequent class, or median."""
    if kind == "multiclass":
        values, counts = np.unique(y, return_counts=True)
        return float(values[counts.argmax()])
    return float(np.mean(y) if kind == "binary" else np.median(y))


def last_activity_rate(last, y, last_new, n_activities: int, kind: str = "binary") -> np.ndarray:
    """``constant`` among the training prefixes with the same last activity, or of all training
    prefixes if the activity is unseen."""
    if kind != "binary":
        table = np.full(n_activities, constant(y, kind))
        for a in np.unique(last):
            table[a] = constant(y[last == a], kind)
        return table[last_new]
    count = np.bincount(last, minlength=n_activities)
    positive = np.bincount(last, weights=y, minlength=n_activities)
    rate = np.where(count > 0, positive / np.maximum(count, 1), np.mean(y))
    return rate[last_new]


def aggregate_prefixes(activity, resource, times, n_activities: int, n_resources: int) -> np.ndarray:
    """Aggregation encoding of every prefix: (cases, positions, features), float32.

    Inputs are right-padded (cases, positions[, 2]) arrays; ``resource`` may be None. Row
    (i, k) uses events 0..k only: activity counts, resource counts, last activity (one-hot),
    prefix length, mean, maximum and standard deviation of the gap, and the elapsed time.
    """
    one_hot = np.eye(n_activities, dtype=np.float32)[activity]
    parts = [one_hot.cumsum(axis=1), one_hot]
    if resource is not None:
        parts.append(np.eye(n_resources, dtype=np.float32)[resource].cumsum(axis=1))
    length = np.broadcast_to(np.arange(1, activity.shape[1] + 1, dtype=np.float32), activity.shape)
    gap = times[..., 0].astype(np.float64)
    mean = gap.cumsum(axis=1) / length
    std = np.sqrt(np.maximum((gap**2).cumsum(axis=1) / length - mean**2, 0))
    scalars = [length, mean, np.maximum.accumulate(gap, axis=1), std, times[..., 1]]
    return np.concatenate([*parts, np.stack(scalars, axis=-1)], axis=-1).astype(np.float32)


def fit_boosting(x, y, x_val, y_val, score, seed: int, learning_rates=(0.03, 0.1), depths=(3, 6),
                 max_iter: int = 500, patience: int = 20, kind: str = "binary"):
    """Histogram gradient boosting; grid and iterations chosen on the validation rows given.

    Returns ``(predict, setting)``; the base rate and None with one class in ``y``. Iterations
    stop early on validation loss (log-loss or squared error), or are fixed at 100 if ``y_val``
    has one value. ``kind`` as in ``fit_probe``. Validation rows of a class that is absent from
    ``y`` cannot enter the loss and are left out of early stopping only.
    """
    if len(np.unique(y)) < 2:
        return fit_probe(x, y, x_val, y_val)
    known = np.ones(len(y_val), dtype=bool) if kind == "regression" else np.isin(y_val, np.unique(y))
    stop = len(np.unique(y_val[known])) >= 2
    booster = HistGradientBoostingRegressor if kind == "regression" else HistGradientBoostingClassifier
    best, best_setting, best_score = None, None, None
    for lr in learning_rates:
        for depth in depths:
            model = booster(
                learning_rate=lr, max_depth=depth, max_iter=max_iter if stop else 100,
                early_stopping=stop, n_iter_no_change=patience, random_state=seed,
            )
            model.fit(x, y, **({"X_val": x_val[known], "y_val": y_val[known]} if stop else {}))
            value = score(y_val, _output(model, x_val, kind))
            if best is None or value > best_score:
                best, best_score = model, value
                best_setting = {"learning_rate": lr, "max_depth": depth, "iterations": int(model.n_iter_)}
    return (lambda q: _output(best, q, kind)), best_setting
