"""Walk-forward evaluation, grader-baseline replication, metrics and model selection."""
from __future__ import annotations

import math
from typing import Callable, Mapping, Protocol, Sequence

import numpy as np
import pandas as pd

from nvda.features import Dataset

BASELINE_WINDOW = 60
BASELINE_CLIP = (0.05, 0.95)
LOG_LOSS_EPS = 1e-15


class LeakageError(RuntimeError):
    """A train/test split would let the model see information from after the prediction date."""


class Estimator(Protocol):
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "Estimator": ...

    def predict_up(self, X: pd.DataFrame) -> np.ndarray: ...


# ---------------------------------------------------------------- baseline


def grader_baseline_probability(labels: Sequence[float]) -> float:
    """Spec baseline: UP fraction over up to the last 60 labelled transitions, clipped to [0.05, 0.95]."""
    recent = list(labels)[-BASELINE_WINDOW:]
    if not recent:
        return 0.5
    return float(min(max(sum(recent) / len(recent), BASELINE_CLIP[0]), BASELINE_CLIP[1]))


# ----------------------------------------------------------------- metrics


def brier(y: Sequence[float], p: Sequence[float]) -> float:
    y_arr, p_arr = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    return float(np.mean((p_arr - y_arr) ** 2))


def metrics_summary(y: Sequence[float], p: Sequence[float]) -> dict[str, float]:
    y_arr, p_arr = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    clipped = np.clip(p_arr, LOG_LOSS_EPS, 1 - LOG_LOSS_EPS)
    predicted_up = p_arr > 0.5  # strictly greater: 0.5 is DOWN, as in the spec
    correct = predicted_up == (y_arr == 1.0)

    up, down = y_arr == 1.0, y_arr == 0.0
    balanced = (
        0.5 * (correct[up].mean() + correct[down].mean()) if up.any() and down.any() else float("nan")
    )
    return {
        "n": int(len(y_arr)),
        "brier": brier(y_arr, p_arr),
        "log_loss": float(-np.mean(y_arr * np.log(clipped) + (1 - y_arr) * np.log(1 - clipped))),
        "accuracy": float(correct.mean()),
        "balanced_accuracy": float(balanced),
        "mean_p": float(p_arr.mean()),
        "up_rate": float(y_arr.mean()),
    }


def block_loss_se(loss: Sequence[float], block: int) -> float:
    """Standard error of the mean loss using consecutive blocks (respects serial dependence)."""
    values = np.asarray(loss, dtype=float)
    n_blocks = len(values) // block
    if n_blocks < 2:
        return 0.0
    means = values[: n_blocks * block].reshape(n_blocks, block).mean(axis=1)
    return float(means.std(ddof=1) / math.sqrt(n_blocks))


def block_bootstrap_skill(
    y: Sequence[float],
    p: Sequence[float],
    baseline_p: Sequence[float],
    block: int = 21,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Brier skill vs the baseline: point estimate and a moving-block bootstrap 95% interval."""
    y_arr = np.asarray(y, dtype=float)
    loss_model = (np.asarray(p, dtype=float) - y_arr) ** 2
    loss_base = (np.asarray(baseline_p, dtype=float) - y_arr) ** 2
    n = len(y_arr)

    def skill(model_loss: np.ndarray, base_loss: np.ndarray) -> np.ndarray:
        denominator = base_loss.mean(axis=-1)
        numerator = model_loss.mean(axis=-1)
        return np.where(denominator > 0, 1.0 - numerator / np.where(denominator > 0, denominator, 1.0), 0.0)

    point = float(skill(loss_model, loss_base))
    width = min(block, n)
    n_blocks = math.ceil(n / width)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - width + 1, size=(n_boot, n_blocks))
    index = (starts[:, :, None] + np.arange(width)).reshape(n_boot, -1)[:, :n]
    samples = skill(loss_model[index], loss_base[index])
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return point, float(lo), float(hi)


# --------------------------------------------------------------- selection


def select_model(summaries: Mapping[str, Mapping[str, float]]) -> str:
    """One-standard-error rule: among models within one SE of the best mean Brier, take the simplest."""
    best_name = min(summaries, key=lambda name: summaries[name]["mean_brier"])
    threshold = summaries[best_name]["mean_brier"] + summaries[best_name]["se"]
    eligible = [name for name, s in summaries.items() if s["mean_brier"] <= threshold]
    return min(eligible, key=lambda name: (summaries[name]["complexity"], summaries[name]["mean_brier"]))


# ------------------------------------------------------------ walk-forward


def walk_forward(
    dataset: Dataset,
    factory: Callable[[], Estimator],
    *,
    start: int,
    end: int,
    block: int = 21,
) -> pd.DataFrame:
    """Expanding-window evaluation over rows ``[start, end)``.

    For each block the model is refit on rows ``[0, s)`` only. The label of the last training row
    is the close of the first test session, which is known at that session's close, so the
    training cutoff never exceeds the first prediction date; this is verified, not assumed.
    """
    n = len(dataset.X)
    if start < 1:
        raise ValueError("walk_forward needs at least one training row (start >= 1)")
    if end > n or start >= end:
        raise ValueError(f"invalid evaluation range [{start}, {end}) for {n} rows")

    pieces: list[pd.DataFrame] = []
    for fold, s in enumerate(range(start, end, block)):
        e = min(s + block, end)
        X_train, y_train = dataset.X.iloc[:s], dataset.y.iloc[:s]
        first_test_date = dataset.X.index[s]
        cutoff = str(dataset.label_dates.iloc[:s].max())
        if cutoff > first_test_date:
            raise LeakageError(f"training labels reach {cutoff}, after first prediction date {first_test_date}")

        probabilities = np.asarray(factory().fit(X_train, y_train).predict_up(dataset.X.iloc[s:e]), dtype=float)
        baseline = [
            grader_baseline_probability(dataset.y.iloc[max(0, t - BASELINE_WINDOW) : t].tolist())
            for t in range(s, e)
        ]
        pieces.append(
            pd.DataFrame(
                {
                    "y": dataset.y.iloc[s:e].astype(int).to_numpy(),
                    "p": probabilities,
                    "baseline_p": baseline,
                    "fold": fold,
                    "train_cutoff": cutoff,
                },
                index=dataset.X.index[s:e],
            )
        )
    return pd.concat(pieces)
