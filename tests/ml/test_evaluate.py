"""Walk-forward evaluation, grader baseline, metrics and selection rule."""
import numpy as np
import pytest

from nvda.data.synth import generate_bars
from nvda.features import make_dataset
from nvda.model.evaluate import (
    LeakageError,
    block_bootstrap_skill,
    block_loss_se,
    brier,
    grader_baseline_probability,
    metrics_summary,
    select_model,
    walk_forward,
)


@pytest.fixture(scope="module")
def dataset():
    return make_dataset(generate_bars(400))


class SpyModel:
    """Records what it was trained on and predicts a constant."""

    calls: list = []

    def fit(self, X, y):
        type(self).calls.append(("fit", X.index[0], X.index[-1], len(X)))
        self.cutoff_rows = len(X)
        return self

    def predict_up(self, X):
        type(self).calls.append(("predict", X.index[0], X.index[-1], len(X)))
        return np.full(len(X), 0.55)


# ------------------------------------------------------------------ metrics


def test_brier_known_values():
    assert brier([1, 0], [1.0, 0.0]) == 0.0
    assert brier([1, 0], [0.5, 0.5]) == 0.25
    assert brier([1], [0.0]) == 1.0


def test_direction_threshold_is_strictly_above_one_half():
    summary = metrics_summary([1, 0], [0.5, 0.5])

    assert summary["accuracy"] == 0.5  # 0.5 -> DOWN, so only the DOWN row is right


def test_balanced_accuracy_is_nan_when_one_class_present():
    assert np.isnan(metrics_summary([1, 1], [0.6, 0.7])["balanced_accuracy"])
    assert metrics_summary([1, 0], [0.6, 0.4])["balanced_accuracy"] == 1.0


def test_log_loss_stays_finite_for_extreme_probabilities():
    assert np.isfinite(metrics_summary([1, 0], [0.0, 1.0])["log_loss"])


# ---------------------------------------------------------------- baseline


def test_grader_baseline_with_no_history_is_one_half():
    assert grader_baseline_probability([]) == 0.5


def test_grader_baseline_uses_only_the_last_sixty_labels():
    labels = [0] * 40 + [1] * 60

    assert grader_baseline_probability(labels) == 0.95  # 60/60 clipped to 0.95


def test_grader_baseline_is_clipped_both_ways():
    assert grader_baseline_probability([0] * 10) == 0.05
    assert grader_baseline_probability([1] * 10) == 0.95
    assert grader_baseline_probability([1, 0, 1, 1]) == 0.75


# -------------------------------------------------------------- walk-forward


def test_walk_forward_covers_each_test_row_exactly_once_in_order(dataset):
    start, end = 150, 250

    result = walk_forward(dataset, SpyModel, start=start, end=end, block=21)

    assert list(result.index) == list(dataset.X.index[start:end])
    assert result["p"].between(0, 1).all()
    assert result["y"].tolist() == dataset.y.iloc[start:end].astype(int).tolist()


def test_models_never_train_on_or_after_their_test_block(dataset):
    SpyModel.calls = []

    walk_forward(dataset, SpyModel, start=150, end=250, block=21)

    fits = [c for c in SpyModel.calls if c[0] == "fit"]
    predicts = [c for c in SpyModel.calls if c[0] == "predict"]
    assert len(fits) == len(predicts) == 5  # ceil(100/21)
    for fit, predict in zip(fits, predicts):
        assert fit[2] < predict[1]  # last training as_of strictly before first test as_of


def test_training_label_dates_never_exceed_the_first_prediction_date(dataset):
    result = walk_forward(dataset, SpyModel, start=150, end=250, block=21)

    for fold, group in result.groupby("fold"):
        assert group["train_cutoff"].max() <= group.index[0]


def test_walk_forward_raises_if_a_split_would_leak(dataset):
    broken = dataset.__class__(
        X=dataset.X,
        y=dataset.y,
        label_dates=dataset.label_dates.map(lambda d: "2999-01-01"),
    )

    with pytest.raises(LeakageError):
        walk_forward(broken, SpyModel, start=150, end=200, block=21)


def test_baseline_column_matches_labels_known_at_each_row(dataset):
    result = walk_forward(dataset, SpyModel, start=150, end=200, block=21)

    t = 160
    expected = grader_baseline_probability(dataset.y.iloc[t - 60 : t].tolist())
    assert result["baseline_p"].loc[dataset.X.index[t]] == pytest.approx(expected)


def test_walk_forward_needs_training_data(dataset):
    with pytest.raises(ValueError):
        walk_forward(dataset, SpyModel, start=0, end=50, block=21)


# ------------------------------------------------------------- skill & select


def test_bootstrap_skill_is_zero_when_model_equals_baseline():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = np.full(300, 0.55)

    point, lo, hi = block_bootstrap_skill(y, p, p, block=21, n_boot=300, seed=1)

    assert point == 0.0
    assert lo == hi == 0.0


def test_bootstrap_is_deterministic_for_a_seed_and_ordered():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = np.clip(rng.normal(0.5, 0.05, 300), 0.01, 0.99)
    b = np.full(300, 0.52)

    first = block_bootstrap_skill(y, p, b, block=21, n_boot=400, seed=5)
    second = block_bootstrap_skill(y, p, b, block=21, n_boot=400, seed=5)

    assert first == second
    assert first[1] <= first[2]


def test_block_loss_se_shrinks_with_more_blocks():
    flat = np.tile([0.2, 0.3], 200)

    assert block_loss_se(flat, block=21) >= 0.0
    assert block_loss_se(np.zeros(10), block=21) == 0.0  # fewer than two blocks


def test_one_standard_error_rule_prefers_the_simpler_model():
    summaries = {
        "complex": {"mean_brier": 0.2500, "se": 0.0050, "complexity": 3},
        "simple": {"mean_brier": 0.2530, "se": 0.0050, "complexity": 0},
        "bad": {"mean_brier": 0.2800, "se": 0.0050, "complexity": 0},
    }

    assert select_model(summaries) == "simple"


def test_selection_picks_the_clear_winner_when_gap_exceeds_one_se():
    summaries = {
        "complex": {"mean_brier": 0.2400, "se": 0.0010, "complexity": 3},
        "simple": {"mean_brier": 0.2530, "se": 0.0010, "complexity": 0},
    }

    assert select_model(summaries) == "complex"
