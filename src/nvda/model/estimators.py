"""Small, picklable estimators sharing a `fit` / `predict_up` interface."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROBABILITY_CLIP = (0.01, 0.99)
BASE_RATE_CLIP = (0.05, 0.95)


def _clip(values: np.ndarray, bounds: tuple[float, float] = PROBABILITY_CLIP) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=float), bounds[0], bounds[1])


def _base_rate(y: pd.Series, window: int | None) -> float:
    recent = y if window is None else y.iloc[-window:]
    return float(np.clip(recent.mean(), *BASE_RATE_CLIP))


class BaseRate:
    """Null model: historical UP fraction (trailing window or all history), clipped."""

    def __init__(self, window: int | None = 60) -> None:
        self.window = window
        self.rate_: float | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaseRate":
        self.rate_ = _base_rate(y, self.window)
        return self

    def predict_up(self, X: pd.DataFrame) -> np.ndarray:
        if self.rate_ is None:
            raise RuntimeError("model is not fitted")
        return np.full(len(X), self.rate_)


class Logistic:
    """Standardised L2 logistic regression."""

    def __init__(self, C: float = 0.1) -> None:
        self.C = C
        self.pipeline_ = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "Logistic":
        self.pipeline_ = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=1000))
        self.pipeline_.fit(X.to_numpy(), y.to_numpy())
        return self

    def predict_up(self, X: pd.DataFrame) -> np.ndarray:
        if self.pipeline_ is None:
            raise RuntimeError("model is not fitted")
        return _clip(self.pipeline_.predict_proba(X.to_numpy())[:, 1])


class ShrunkLogistic:
    """Logistic probabilities pulled toward the training base rate: p = base + lam * (p_lr - base)."""

    def __init__(self, C: float = 0.1, lam: float = 0.5) -> None:
        self.C = C
        self.lam = lam
        self.logistic_ = Logistic(C)
        self.base_: float | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ShrunkLogistic":
        self.logistic_.fit(X, y)
        self.base_ = _base_rate(y, None)
        return self

    def predict_up(self, X: pd.DataFrame) -> np.ndarray:
        if self.base_ is None:
            raise RuntimeError("model is not fitted")
        raw = self.logistic_.predict_up(X)
        return _clip(self.base_ + self.lam * (raw - self.base_))


class Boosted:
    """Shallow, heavily regularised gradient boosting."""

    def __init__(self) -> None:
        self.model_ = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "Boosted":
        self.model_ = HistGradientBoostingClassifier(
            max_depth=2,
            learning_rate=0.03,
            max_iter=100,
            min_samples_leaf=50,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=0,
        )
        self.model_.fit(X.to_numpy(), y.to_numpy())
        return self

    def predict_up(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("model is not fitted")
        return _clip(self.model_.predict_proba(X.to_numpy())[:, 1])
