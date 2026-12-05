"""Past-only features and next-session labels.

Every feature at row t is a function of rows <= t only. Rolling statistics are computed
window-by-window (not incrementally), so a value does not depend on how much earlier
history exists: computing on ``bars[:t+1]`` gives exactly the value computed on all bars.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

FEATURE_COLUMNS: tuple[str, ...] = (
    "ret_1",
    "ret_2",
    "ret_3",
    "ret_5",
    "ret_10",
    "ret_20",
    "vol_5",
    "vol_10",
    "vol_20",
    "volz_20",
    "volz_60",
    "range_pct",
    "oc_ret",
    "close_loc",
    "ma20_dist",
    "is_monday",
    "is_friday",
)

# Longest lookback is the 60-row volume window, so row index 59 is the first complete row.
WARMUP_ROWS = 59

_BAR_COLUMNS = ["date", "open", "high", "low", "close", "volume"]


@dataclass(frozen=True)
class Dataset:
    """Labelled, complete rows. `label_dates[i]` is the session whose close defines y[i]."""

    X: pd.DataFrame
    y: pd.Series
    label_dates: pd.Series


def _frame(bars: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(list(bars), columns=_BAR_COLUMNS)
    frame = frame.sort_values("date", kind="stable").reset_index(drop=True)
    for column in _BAR_COLUMNS[1:]:
        frame[column] = frame[column].astype(float)
    return frame


def _rolling(values: np.ndarray, window: int, statistic: str) -> np.ndarray:
    """Trailing-window mean/std ending at each row; NaN until the window is full."""
    out = np.full(len(values), np.nan)
    if len(values) < window:
        return out
    windows = sliding_window_view(values, window)
    out[window - 1 :] = windows.mean(axis=1) if statistic == "mean" else windows.std(axis=1, ddof=1)
    return out


def _volume_zscore(log_volume: np.ndarray, window: int) -> np.ndarray:
    mean = _rolling(log_volume, window, "mean")
    std = _rolling(log_volume, window, "std")
    safe = np.where(std > 0, std, 1.0)
    return np.where(np.isnan(std), np.nan, np.where(std > 0, (log_volume - mean) / safe, 0.0))


def build_features(bars: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Feature table indexed by session date. Rows inside the warm-up contain NaN."""
    frame = _frame(bars)
    close = frame["close"].to_numpy()
    log_close = np.log(close)
    log_volume = np.log1p(frame["volume"].to_numpy())
    high, low, open_ = frame["high"].to_numpy(), frame["low"].to_numpy(), frame["open"].to_numpy()

    ret_1 = np.full(len(frame), np.nan)
    ret_1[1:] = np.diff(log_close)

    features: dict[str, np.ndarray] = {}
    for lag in (1, 2, 3, 5, 10, 20):
        shifted = np.full(len(frame), np.nan)
        shifted[lag:] = log_close[lag:] - log_close[:-lag]
        features[f"ret_{lag}"] = shifted
    for window in (5, 10, 20):
        features[f"vol_{window}"] = _rolling(ret_1, window, "std")
    features["volz_20"] = _volume_zscore(log_volume, 20)
    features["volz_60"] = _volume_zscore(log_volume, 60)

    day_range = high - low
    features["range_pct"] = day_range / close
    features["oc_ret"] = np.log(close / open_)
    features["close_loc"] = np.where(day_range > 0, (close - low) / np.where(day_range > 0, day_range, 1.0), 0.5)
    features["ma20_dist"] = close / _rolling(close, 20, "mean") - 1.0

    weekday = pd.to_datetime(frame["date"]).dt.dayofweek.to_numpy()
    features["is_monday"] = (weekday == 0).astype(float)
    features["is_friday"] = (weekday == 4).astype(float)

    table = pd.DataFrame(features, index=pd.Index(frame["date"], name="as_of"))
    return table.loc[:, list(FEATURE_COLUMNS)]


def build_labels(bars: Sequence[Mapping[str, Any]]) -> pd.Series:
    """1.0 if the next session closes strictly higher, else 0.0 (ties are DOWN); NaN for the last row."""
    frame = _frame(bars)
    close = frame["close"].to_numpy()
    labels = np.full(len(frame), np.nan)
    if len(frame) > 1:
        labels[:-1] = (close[1:] > close[:-1]).astype(float)
    return pd.Series(labels, index=pd.Index(frame["date"], name="as_of"), name="y")


def make_dataset(bars: Sequence[Mapping[str, Any]]) -> Dataset:
    """Complete feature rows that also have a known label, in chronological order."""
    frame = _frame(bars)
    features = build_features(bars)
    labels = build_labels(bars)
    next_dates = pd.Series(frame["date"].shift(-1).to_numpy(), index=features.index, name="label_date")

    keep = features.notna().all(axis=1) & labels.notna()
    return Dataset(X=features[keep], y=labels[keep], label_dates=next_dates[keep])
