"""Predictive quality of a linear model on held-out data."""

from __future__ import annotations

import numpy as np

from .problems import sigmoid


def rmse(X, y, w, offset: float = 0.0) -> float:
    return float(np.sqrt(np.mean((X @ w + offset - y) ** 2)))


def r2(X, y, w, offset: float = 0.0) -> float:
    resid = y - (X @ w + offset)
    return float(1.0 - resid @ resid / np.sum((y - y.mean()) ** 2))


def accuracy(X, y, w) -> float:
    """Share of correct signs, labels in {-1, +1}."""
    return float(np.mean(np.where(X @ w >= 0, 1.0, -1.0) == y))


def log_loss(X, y, w) -> float:
    return float(np.mean(np.logaddexp(0.0, -y * (X @ w))))


def auc(X, y, w) -> float:
    """Area under the ROC curve: the probability that a positive row scores above a negative one."""
    scores = X @ w
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    for s in np.unique(scores):  # average ranks over ties
        tie = scores == s
        if tie.sum() > 1:
            ranks[tie] = ranks[tie].mean()
    pos = y > 0
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def predict_proba(X, w) -> np.ndarray:
    return sigmoid(X @ w)
