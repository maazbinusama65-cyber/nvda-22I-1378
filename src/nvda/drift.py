"""Feature and performance drift detection. Pure functions; every threshold is a frozen constant.

Rationale for each constant is in DECISIONS.md (D8). Malformed rows never reach this module
(``validate_records`` drops them), so they cannot register as drift: that is a data-quality event.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy import stats

from nvda._ports_stub import DriftResult, MaturedPrediction
from nvda.data.validate import Bar

# ---- feature drift -------------------------------------------------------------------------
REFERENCE_ROWS = 250  # about one trading year of history the recent window is compared with
RECENT_ROWS = 60  # about one quarter of the newest sessions
MIN_REFERENCE_SAMPLES = 150  # fewer clean reference values: no verdict
MIN_RECENT_SAMPLES = 40  # fewer clean recent values: no verdict
VOL_WINDOW = 20  # rolling volatility = std of daily log returns over this many sessions
PSI_BINS = 5  # reference quintiles; more bins inflate PSI noise at these sample sizes
PSI_THRESHOLD = 0.25  # conventional "significant shift" cut-off for PSI
KS_ALPHA = 0.001  # a feature only counts when the KS test agrees at this level
MIN_DRIFTED_FEATURES = 2  # of the 3 monitored features, and daily_return must be one of them
PRIMARY_FEATURE = "daily_return"  # return scale is what the model consumes and has the honest (near-iid) null

FEATURES = ("daily_return", "rolling_volatility", "log_volume")

# ---- performance drift ---------------------------------------------------------------------
PERF_RECENT_LABELS = 60  # newest matured predictions scored
MIN_MATURED_LABELS = 60  # fewer matured labels than this: no verdict
PERF_REFERENCE_BRIER = 0.25  # a coin-flip forecast; used when no older matured history exists
MIN_PERF_REFERENCE_LABELS = 60  # older matured labels needed to use them as the reference
BRIER_DEGRADATION = 0.03  # recent Brier must exceed the reference by this much (about 12% of 0.25)


def population_stability_index(reference: np.ndarray, recent: np.ndarray, bins: int = PSI_BINS) -> float:
    """PSI of `recent` against quantile bins of `reference` (open-ended outer bins)."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    ref_share = np.bincount(np.searchsorted(edges, reference, side="right"), minlength=len(edges) + 1) / len(reference)
    new_share = np.bincount(np.searchsorted(edges, recent, side="right"), minlength=len(edges) + 1) / len(recent)
    floor = 1e-4  # empty bins would give infinite PSI
    ref_share, new_share = np.clip(ref_share, floor, None), np.clip(new_share, floor, None)
    return float(np.sum((new_share - ref_share) * np.log(new_share / ref_share)))


def _series(bars: Sequence[Bar]) -> dict[str, np.ndarray]:
    ordered = sorted(bars, key=lambda b: b["date"])
    close = np.array([float(b["close"]) for b in ordered])
    volume = np.array([float(b["volume"]) for b in ordered])
    returns = np.diff(np.log(close))  # returns[i] ends at row i+1
    vol = np.full(len(returns), np.nan)
    for i in range(VOL_WINDOW - 1, len(returns)):
        vol[i] = returns[i - VOL_WINDOW + 1 : i + 1].std(ddof=1)
    return {"daily_return": returns, "rolling_volatility": vol, "log_volume": np.log1p(volume[1:])}


def check_feature_drift(bars: Sequence[Bar]) -> DriftResult:
    window = f"recent={RECENT_ROWS} vs reference={REFERENCE_ROWS}"
    series = _series(bars)
    details: dict[str, Any] = {"features": {}}
    drifted: list[str] = []
    worst = 0.0
    for name in FEATURES:
        values = series[name]
        recent = values[-RECENT_ROWS:]
        reference = values[-(RECENT_ROWS + REFERENCE_ROWS) : -RECENT_ROWS]
        recent, reference = recent[np.isfinite(recent)], reference[np.isfinite(reference)]
        if len(recent) < MIN_RECENT_SAMPLES or len(reference) < MIN_REFERENCE_SAMPLES:
            details["insufficient_samples"] = {"recent": int(len(recent)), "reference": int(len(reference)), "feature": name}
            return DriftResult(False, None, PSI_THRESHOLD, window, "none", details)
        psi = population_stability_index(reference, recent)
        ks_stat, ks_p = stats.ks_2samp(reference, recent)
        is_drift = bool(psi >= PSI_THRESHOLD and ks_p < KS_ALPHA)
        details["features"][name] = {"psi": psi, "ks_statistic": float(ks_stat), "ks_p": float(ks_p), "drifted": is_drift}
        worst = max(worst, psi)
        if is_drift:
            drifted.append(name)
    detected = len(drifted) >= MIN_DRIFTED_FEATURES and PRIMARY_FEATURE in drifted
    details["drifted_features"] = drifted
    return DriftResult(detected, worst, PSI_THRESHOLD, window, "feature" if detected else "none", details)


def _brier_and_accuracy(items: Sequence[MaturedPrediction]) -> tuple[float, float]:
    p = np.array([m.probability_up for m in items])
    y = np.array([m.outcome_up for m in items], dtype=float)
    return float(np.mean((p - y) ** 2)), float(np.mean((p >= 0.5) == (y == 1)))


def _usable(m: MaturedPrediction, last_date: str) -> bool:
    return (
        m.outcome_up in (0, 1)
        and isinstance(m.probability_up, (int, float))
        and math.isfinite(m.probability_up)
        and 0.0 <= m.probability_up <= 1.0
        and m.target_date <= last_date  # the label must really have matured as of the latest bar
    )


def check_performance_drift(bars: Sequence[Bar], matured: Sequence[MaturedPrediction]) -> DriftResult:
    window = f"recent={PERF_RECENT_LABELS} matured labels"
    last_date = max((b["date"] for b in bars), default="")
    usable = sorted((m for m in matured if _usable(m, last_date)), key=lambda m: (m.target_date, m.as_of))
    details: dict[str, Any] = {"n_matured": len(usable)}
    if len(usable) < MIN_MATURED_LABELS:
        details["insufficient_labels"] = True
        return DriftResult(False, None, BRIER_DEGRADATION, window, "none", details)

    recent, older = usable[-PERF_RECENT_LABELS:], usable[:-PERF_RECENT_LABELS]
    recent_brier, recent_acc = _brier_and_accuracy(recent)
    if len(older) >= MIN_PERF_REFERENCE_LABELS:
        reference, ref_acc = _brier_and_accuracy(older)
        source = "older_matured"
    else:
        reference, ref_acc, source = PERF_REFERENCE_BRIER, None, "coin_flip"
    degradation = recent_brier - reference
    details.update(
        recent_brier=recent_brier, recent_accuracy=recent_acc, reference_brier=reference,
        reference_accuracy=ref_acc, reference_source=source,
    )
    detected = bool(degradation >= BRIER_DEGRADATION)
    return DriftResult(detected, degradation, BRIER_DEGRADATION, window, "performance" if detected else "none", details)


def check_drift(bars: Sequence[Bar], matured: Sequence[MaturedPrediction]) -> DriftResult:
    """Feature drift first (needs no labels), then performance drift. Both verdicts are kept in `details`."""
    feature = check_feature_drift(bars)
    performance = check_performance_drift(bars, matured)
    chosen = feature if feature.detected else performance if performance.detected else feature
    details = {**chosen.details, "feature_check": feature.details, "performance_check": performance.details}
    return DriftResult(chosen.detected, chosen.statistic, chosen.threshold, chosen.window, chosen.kind, details)


class DriftDetector:
    """`DriftChecker` implementation: stateless wrapper around :func:`check_drift`."""

    def check(self, bars: Sequence[Bar], matured: Sequence[MaturedPrediction]) -> DriftResult:
        return check_drift(bars, matured)
