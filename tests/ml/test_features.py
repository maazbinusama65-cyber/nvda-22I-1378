"""Leakage safety of features and labels (Phase 2 gate)."""
import copy
import random

import numpy as np
import pandas as pd
import pytest

from nvda.data.synth import generate_bars
from nvda.features import FEATURE_COLUMNS, WARMUP_ROWS, build_features, build_labels, make_dataset

N = 300


@pytest.fixture(scope="module")
def bars():
    return generate_bars(N)


def test_labels_follow_the_spec_rule_including_ties():
    bars = [
        {"date": "2025-03-06", "open": 1, "high": 2, "low": 1, "close": 123.0, "volume": 1},
        {"date": "2025-03-07", "open": 1, "high": 2, "low": 1, "close": 125.0, "volume": 1},  # up
        {"date": "2025-03-10", "open": 1, "high": 2, "low": 1, "close": 121.0, "volume": 1},  # down
        {"date": "2025-03-11", "open": 1, "high": 2, "low": 1, "close": 121.0, "volume": 1},  # tie
    ]

    labels = build_labels(bars)

    assert list(labels.index) == ["2025-03-06", "2025-03-07", "2025-03-10", "2025-03-11"]
    assert labels.iloc[0] == 1.0  # README example: Mar 6 -> UP
    assert labels.iloc[1] == 0.0  # Mar 7 -> DOWN
    assert labels.iloc[2] == 0.0  # tie is DOWN
    assert np.isnan(labels.iloc[3])  # last row has no known next session


def test_first_complete_feature_row_is_the_documented_warmup(bars):
    features = build_features(bars)

    complete = features.notna().all(axis=1)
    assert not complete.iloc[: WARMUP_ROWS].any()
    assert complete.iloc[WARMUP_ROWS:].all()
    assert list(features.columns) == list(FEATURE_COLUMNS)


@pytest.mark.parametrize("t", [WARMUP_ROWS, 100, 187, N - 1])
def test_features_at_t_ignore_everything_after_t(bars, t):
    """Truncation invariance: computing on bars[:t+1] must match computing on all bars."""
    full = build_features(bars).iloc[t]
    truncated = build_features(bars[: t + 1]).iloc[-1]

    np.testing.assert_allclose(truncated.to_numpy(), full.to_numpy(), rtol=0, atol=1e-12, equal_nan=True)


def test_scrambling_the_future_does_not_change_past_features(bars):
    t = 150
    scrambled = copy.deepcopy(bars)
    future = scrambled[t + 1 :]
    random.Random(7).shuffle(future)
    for i, row in enumerate(future):  # keep dates ordered, scramble the prices
        row["date"] = bars[t + 1 + i]["date"]
    scrambled[t + 1 :] = future

    before = build_features(bars).iloc[: t + 1]
    after = build_features(scrambled).iloc[: t + 1]

    pd.testing.assert_frame_equal(before, after)


def test_flat_day_has_neutral_close_location():
    flat = generate_bars(80)
    flat[70].update(open=50.0, high=50.0, low=50.0, close=50.0)

    features = build_features(flat)

    assert features["close_loc"].iloc[70] == 0.5


def test_building_features_does_not_mutate_input(bars):
    snapshot = copy.deepcopy(bars)

    build_features(bars)
    build_labels(bars)

    assert bars == snapshot


def test_dataset_drops_warmup_and_unlabelled_last_row(bars):
    dataset = make_dataset(bars)

    assert len(dataset.X) == N - WARMUP_ROWS - 1
    assert dataset.X.index[0] == bars[WARMUP_ROWS]["date"]
    assert dataset.X.index[-1] == bars[-2]["date"]
    assert dataset.X.index.equals(dataset.y.index)
    assert not dataset.X.isna().any().any()
    assert set(dataset.y.unique()) <= {0.0, 1.0}


def test_label_date_is_the_next_session_so_training_cutoff_is_measurable(bars):
    dataset = make_dataset(bars)

    dates = [b["date"] for b in bars]
    for as_of, label_date in zip(dataset.X.index, dataset.label_dates):
        assert dates.index(label_date) == dates.index(as_of) + 1
        assert label_date > as_of


def test_dataset_survives_unsorted_input(bars):
    shuffled = list(bars)
    random.Random(3).shuffle(shuffled)

    pd.testing.assert_frame_equal(make_dataset(shuffled).X, make_dataset(bars).X)
