"""Linear probe on frozen embeddings."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import evaluate, selection_score

DEFAULT_CS = (0.001, 0.01, 0.1, 1.0, 10.0)


def labelled_subset(y: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Sorted indices of a class-stratified labelled subset, at least one per class.

    For one seed the subsets are nested: a larger fraction contains a smaller one.
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    rng = np.random.default_rng(seed)
    chosen = []
    for label in np.unique(y):
        members = rng.permutation(np.flatnonzero(y == label))
        chosen.append(members[: max(1, int(round(fraction * len(members))))])
    return np.sort(np.concatenate(chosen))


def linear_probe(train, val, test, fraction: float, seed: int, cs=DEFAULT_CS) -> dict[str, float]:
    """Fit logistic regression on a labelled fraction and return the test metrics.

    ``train``, ``val`` and ``test`` are ``(embeddings, labels)`` pairs. Inputs are
    standardised with labelled-subset statistics. C is chosen by AUC on the whole
    validation split, whatever the fraction; ties go to the smaller C. The model is not
    refitted on validation data.
    """
    x, y = train
    idx = labelled_subset(y, fraction, seed)
    if len(np.unique(y[idx])) < 2:
        return evaluate(test[1], np.full(len(test[1]), y[idx].mean()))
    best, best_score = None, None
    for c in sorted(cs):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))
        model.fit(x[idx], y[idx])
        score = selection_score(val[1], model.predict_proba(val[0])[:, 1])
        if best is None or score > best_score:
            best, best_score = model, score
    return evaluate(test[1], best.predict_proba(test[0])[:, 1])
