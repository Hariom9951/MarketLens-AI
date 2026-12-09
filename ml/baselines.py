"""Naive forecasting baselines for honest model benchmarking."""

from __future__ import annotations

import numpy as np


class MajorityClassBaseline:
    """Predicts the modal direction observed in the training set."""

    def __init__(self):
        self.majority_class_ = 1
        self.prob_up_ = 0.5

    def fit(self, X, y):
        mean_val = float(np.mean(y)) if len(y) else 0.5
        self.majority_class_ = int(mean_val >= 0.5)
        self.prob_up_ = float(np.clip(mean_val, 0.01, 0.99))
        return self

    def predict(self, X):
        return np.full(len(X), self.majority_class_, dtype=int)

    def predict_proba(self, X):
        p1 = np.full(len(X), self.prob_up_, dtype=float)
        return np.column_stack([1.0 - p1, p1])


class MomentumPersistenceBaseline:
    """Predicts direction matches the most recent 1-day return (feature index 0 = ret_1)."""

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        arr = np.asarray(X, dtype=float)
        return (arr[:, 0] > 0.0).astype(int)

    def predict_proba(self, X):
        preds = self.predict(X).astype(float)
        p1 = np.where(preds == 1, 0.55, 0.45)
        return np.column_stack([1.0 - p1, p1])


class RandomWalkReturnBaseline:
    """Persistence baseline: expected return is 0.0 (next price == current price)."""

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=float)
