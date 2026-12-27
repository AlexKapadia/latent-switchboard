"""Linear probe on frozen embeddings."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

from .metrics import evaluate, selection_score

DEFAULT_CS = (0.01, 0.1, 1.0, 10.0)  # PREREGISTRATION.md section 10
MIN_VALIDATION_FRACTION = 0.1  # PREREGISTRATION.md deviation 8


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


def validation_fraction(fraction: float) -> float:
    """Share of validation labels that selection may use at a training label fraction."""
    return max(fraction, MIN_VALIDATION_FRACTION)


def validation_subset(y_val: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Indices of the validation cases that selection may use."""
    return labelled_subset(y_val, validation_fraction(fraction), seed)


def fit_probe(x, y, x_val, y_val, score=selection_score, cs=DEFAULT_CS, kind: str = "binary"):
    """Linear probe with C chosen by ``score(y_val, prediction)``; ties go to the smaller C.

    ``kind`` sets the model and what ``predict`` returns: ``binary``, logistic regression and the
    probability of class 1; ``multiclass``, multinomial logistic regression and the predicted
    class; ``regression``, ridge regression with penalty 1 / C on ``y`` as given.
    Returns ``(predict, c)``. Inputs are standardised with the statistics of ``x``. With one
    value in ``y`` the prediction is that constant and ``c`` is None.
    """
    if len(np.unique(y)) < 2:
        rate = float(np.mean(y))
        return (lambda q: np.full(len(q), rate)), None
    x = np.asarray(x)
    mean, std = x.mean(axis=0), x.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std).astype(x.dtype)
    scaled, scaled_val = (x - mean) / std, (x_val - mean) / std
    best, best_c, best_score = None, None, None
    for c in sorted(cs):
        if kind == "binary":  # exact Newton steps: fast when rows far outnumber columns
            model = LogisticRegression(C=c, solver="newton-cholesky", max_iter=200)
        elif kind == "multiclass":
            model = LogisticRegression(C=c, max_iter=300)
        elif kind == "regression":
            model = Ridge(alpha=1 / c)
        else:
            raise ValueError(f"unknown kind {kind!r}")
        value = score(y_val, _output(model.fit(scaled, y), scaled_val, kind))
        if best is None or value > best_score:
            best, best_c, best_score = model, c, value
    return (lambda q: _output(best, (q - mean) / std, kind)), best_c


def _output(model, x, kind: str) -> np.ndarray:
    return model.predict_proba(x)[:, 1] if kind == "binary" else model.predict(x)


def linear_probe(train, val, test, fraction: float, seed: int, cs=DEFAULT_CS) -> dict[str, float]:
    """Fit logistic regression on a labelled fraction and return the test metrics.

    ``train``, ``val`` and ``test`` are ``(embeddings, labels)`` pairs. C is chosen by AUC on
    ``validation_subset``. The model is not refitted on validation data.
    """
    x, y = train
    idx, allowed = labelled_subset(y, fraction, seed), validation_subset(val[1], fraction, seed)
    predict, _ = fit_probe(x[idx], y[idx], val[0][allowed], val[1][allowed], cs=cs)
    return evaluate(test[1], predict(test[0]))
