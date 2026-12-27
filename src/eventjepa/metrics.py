"""Evaluation metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def auc(y_true, scores) -> float:
    """Area under the ROC curve; NaN when only one class is present."""
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores))


def accuracy(y_true, probabilities, threshold: float = 0.5) -> float:
    predicted = np.asarray(probabilities) >= threshold
    return float(np.mean(predicted == np.asarray(y_true).astype(bool)))


def evaluate(y_true, probabilities) -> dict[str, float]:
    return {"auc": auc(y_true, probabilities), "accuracy": accuracy(y_true, probabilities)}


def selection_score(y_true, scores) -> float:
    """Validation AUC for model selection; an undefined AUC ranks last."""
    value = auc(y_true, scores)
    return -np.inf if np.isnan(value) else value


def prefix_auc(y_true, scores, lengths) -> tuple[float, dict[int, tuple[float, int]]]:
    """AUC per prefix length and their mean weighted by the number of prefixes.

    One row per prefix. Lengths at which only one class occurs have no AUC; they are kept as
    NaN in the returned table and left out of the mean. The mean is NaN if none is defined.
    """
    y_true, scores, lengths = np.asarray(y_true), np.asarray(scores), np.asarray(lengths)
    table = {}
    for k in np.unique(lengths):
        at = lengths == k
        table[int(k)] = (auc(y_true[at], scores[at]), int(at.sum()))
    defined = [(v, n) for v, n in table.values() if not np.isnan(v)]
    if not defined:
        return float("nan"), table
    values, weights = np.array(defined).T
    return float(np.average(values, weights=weights)), table


def macro_f1(y_true, predicted) -> float:
    """Unweighted mean F1 over the classes that occur in the labels or the predictions."""
    return float(f1_score(np.asarray(y_true).astype(int), np.asarray(predicted).astype(int), average="macro", zero_division=0))


def prefix_mean(values, lengths) -> tuple[float, dict[int, tuple[float, int]]]:
    """Mean of a per-prefix quantity, overall and per prefix length with counts."""
    values, lengths = np.asarray(values, dtype=float), np.asarray(lengths)
    table = {int(k): (float(values[lengths == k].mean()), int((lengths == k).sum())) for k in np.unique(lengths)}
    return float(values.mean()), table
