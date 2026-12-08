"""Threshold tuning may only look at training rows."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from imqai.modeling import best_threshold, tuned_threshold

SEEN_ROWS: set = set()   # row labels the spy model was given (fit or predict), shared by all clones


class SpyClassifier(ClassifierMixin, BaseEstimator):
    """Records every row label it sees; predicts from the first column."""

    def fit(self, X, y):
        SEEN_ROWS.update(X.index)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        SEEN_ROWS.update(X.index)
        p = 1 / (1 + np.exp(-X.iloc[:, 0].to_numpy()))
        return np.column_stack([1 - p, p])


def test_tuned_threshold_uses_only_training_rows():
    rng = np.random.default_rng(0)
    n_groups, parts = 40, 6
    groups = np.repeat(np.arange(n_groups), parts)
    y = np.repeat(rng.integers(0, 2, n_groups), parts)
    X = pd.DataFrame({"signal": y * 2.0 + rng.normal(size=len(y))}, index=np.arange(len(y)) + 1000)

    train = groups < 30                     # first 30 groups = training rows, last 10 = test rows
    SEEN_ROWS.clear()
    thr = tuned_threshold(SpyClassifier(), X[train], y[train], groups[train], seed=0)

    assert 0.0 <= thr <= 1.0
    assert SEEN_ROWS, "the spy was never called"
    assert SEEN_ROWS <= set(X.index[train])
    assert SEEN_ROWS.isdisjoint(X.index[~train])


def test_best_threshold_separates_clean_scores():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    thr = best_threshold(y, p)
    assert ((p >= thr) == y.astype(bool)).all()


def test_best_threshold_falls_back_to_half_for_constant_scores():
    assert best_threshold(np.array([0, 1]), np.array([0.4, 0.4])) == 0.5
