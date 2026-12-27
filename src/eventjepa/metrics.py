"""Evaluation metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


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
