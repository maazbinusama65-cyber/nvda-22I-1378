"""Drift detection: quiet on stable data, loud on a regime shift, honest about missing samples."""
import os
from pathlib import Path

import pytest

from nvda._ports_stub import MaturedPrediction
from nvda.data.loader import load_clean_csv
from nvda.data.synth import generate_bars, shifted_continuation
from nvda.drift import (
    BRIER_DEGRADATION,
    DriftDetector,
    check_drift,
    check_feature_drift,
    check_performance_drift,
    population_stability_index,
)

import numpy as np

REPO = Path(__file__).resolve().parents[2]
REAL_CSV = Path(os.environ.get("NVDA_CSV", REPO / "data" / "raw" / "nvda.csv"))


def matured(n, *, p_fn, y_fn, start_index=0):
    return [
        MaturedPrediction(f"a{i:04d}", f"t{i:04d}", p_fn(i), y_fn(i)) for i in range(start_index, start_index + n)
    ]


@pytest.fixture()
def bars_for_perf():
    # target dates "tNNNN" sort below any real date? use a far-future last bar instead
    return [{"date": "t9999", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1}]


# ----------------------------------------------------------------- feature drift


@pytest.mark.parametrize("seed", [1378, 1, 2, 3, 4])
def test_no_false_alarm_on_stable_synthetic_data(seed):
    bars = generate_bars(1200, seed=seed)
    alarms = [e for e in range(310, len(bars) + 1, 7) if check_feature_drift(bars[:e]).detected]
    assert alarms == []


@pytest.mark.skipif(not REAL_CSV.is_file(), reason="DVC data not pulled")
def test_no_false_alarm_on_stable_real_v1_data():
    bars = list(load_clean_csv(REAL_CSV).clean)
    alarms = [e for e in range(310, len(bars) + 1, 5) if check_feature_drift(bars[:e]).detected]
    assert alarms == []


def test_regime_shift_is_detected():
    base = generate_bars(400)
    bars = base + shifted_continuation(base[-1], 70)
    result = check_feature_drift(bars)
    assert result.detected and result.kind == "feature"
    assert "daily_return" in result.details["drifted_features"]
    assert result.statistic >= result.threshold


def test_shift_not_yet_visible_in_a_few_rows():
    base = generate_bars(400)
    assert not check_feature_drift(base + shifted_continuation(base[-1], 8)).detected


def test_too_little_history_gives_no_verdict():
    result = check_feature_drift(generate_bars(120))
    assert not result.detected and result.kind == "none"
    assert "insufficient_samples" in result.details


def test_unsorted_input_is_handled():
    base = generate_bars(400)
    bars = base + shifted_continuation(base[-1], 70)
    assert check_feature_drift(list(reversed(bars))).detected


def test_psi_is_zero_for_identical_and_large_for_shifted():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=500)
    assert population_stability_index(ref, ref) < 0.01
    assert population_stability_index(ref, ref + 3) > 1.0


def test_psi_survives_constant_reference():
    assert np.isfinite(population_stability_index(np.zeros(100), np.ones(50)))


# ------------------------------------------------------------ performance drift


def test_performance_needs_enough_matured_labels(bars_for_perf):
    items = matured(30, p_fn=lambda i: 0.9, y_fn=lambda i: 0)
    result = check_performance_drift(bars_for_perf, items)
    assert not result.detected and result.details["insufficient_labels"]


def test_performance_drift_vs_coin_flip_reference(bars_for_perf):
    items = matured(60, p_fn=lambda i: 0.9, y_fn=lambda i: 0)  # confidently wrong: Brier 0.81
    result = check_performance_drift(bars_for_perf, items)
    assert result.detected and result.kind == "performance"
    assert result.details["reference_source"] == "coin_flip"
    assert result.statistic >= BRIER_DEGRADATION


def test_performance_drift_vs_older_matured_reference(bars_for_perf):
    good = matured(80, p_fn=lambda i: 0.8, y_fn=lambda i: 1)
    bad = matured(60, p_fn=lambda i: 0.8, y_fn=lambda i: 0, start_index=80)
    result = check_performance_drift(bars_for_perf, good + bad)
    assert result.detected and result.details["reference_source"] == "older_matured"
    assert result.details["recent_brier"] > result.details["reference_brier"]


def test_stable_performance_is_quiet(bars_for_perf):
    items = matured(200, p_fn=lambda i: 0.55, y_fn=lambda i: i % 2)
    assert not check_performance_drift(bars_for_perf, items).detected


def test_unmatured_and_invalid_predictions_are_ignored():
    bars = [{"date": "t0100", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1}]
    future = matured(100, p_fn=lambda i: 0.99, y_fn=lambda i: 0, start_index=200)  # targets after last bar
    bad = [MaturedPrediction("a", "t0001", float("nan"), 1), MaturedPrediction("a", "t0002", 1.5, 1),
           MaturedPrediction("a", "t0003", 0.5, 7)]
    result = check_performance_drift(bars, future + bad)
    assert not result.detected and result.details["n_matured"] == 0


# ------------------------------------------------------------------- combined


def test_check_drift_reports_feature_before_performance(bars_for_perf):
    base = generate_bars(400)
    bars = base + shifted_continuation(base[-1], 70)
    result = DriftDetector().check(bars, [])
    assert result.detected and result.kind == "feature"
    assert "performance_check" in result.details


def test_check_drift_falls_back_to_performance():
    bars = generate_bars(400)
    last = bars[-1]["date"]
    items = [MaturedPrediction(f"a{i}", last, 0.9, 0) for i in range(60)]
    result = check_drift(bars, items)
    assert result.detected and result.kind == "performance"


def test_check_drift_quiet_when_nothing_wrong():
    result = check_drift(generate_bars(400), [])
    assert not result.detected and result.kind == "none"
