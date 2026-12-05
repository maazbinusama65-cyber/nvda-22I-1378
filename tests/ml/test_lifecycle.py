"""Training cycle: gate, registry and MLflow lineage working together."""
import numpy as np
import pytest

mlflow = pytest.importorskip("mlflow")

from nvda.data.synth import generate_bars
from nvda.features import make_dataset
from nvda.model.estimators import BaseRate
from nvda.model.gate import GateConfig
from nvda.model.lifecycle import compare_on_holdout, run_training_cycle
from nvda.model.registry import ModelRegistry

# Synthetic labels are pure noise, so noise decides tiny Brier gaps. Tests that need a
# deterministic gate outcome relax only the noise-sensitive criteria; the frozen defaults
# are asserted separately in test_gate.py.
LENIENT = GateConfig(min_improvement=0.0, max_baseline_excess=0.05)
FACTORY = "shrunk_c0.01_l0.25"


@pytest.fixture()
def bars():
    return generate_bars(700)


@pytest.fixture()
def env(tmp_path):
    return {"registry": ModelRegistry(tmp_path / "registry"), "tracking_uri": (tmp_path / "mlruns").as_uri()}


def cycle(bars, env, **kwargs):
    return run_training_cycle(
        bars,
        registry=env["registry"],
        factory_name=FACTORY,
        tracking_uri=env["tracking_uri"],
        experiment="nvda-test",
        gate=kwargs.pop("gate", LENIENT),
        **kwargs,
    )


def test_first_cycle_promotes_and_serves_a_model(bars, env):
    result = cycle(bars, env)

    assert result.decision == "promoted"
    assert result.version == "nvda-v1"
    model, manifest = env["registry"].load_current()
    assert manifest["model_version"] == "nvda-v1"
    assert manifest["trained_through"] == bars[-1]["date"]
    assert len(manifest["data_sha256"]) == 64
    probabilities = model.predict_up(make_dataset(bars).X.iloc[-5:])
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_candidate_that_does_not_improve_is_rejected_and_incumbent_keeps_serving(bars, env):
    cycle(bars, env)  # v1 serving

    strict = GateConfig(min_improvement=0.05, max_baseline_excess=0.05)  # impossible margin
    result = cycle(bars, env, gate=strict)

    assert result.decision == "rejected"
    assert "NO_IMPROVEMENT" in result.reasons
    assert env["registry"].current()["version"] == "nvda-v1"
    assert [r["action"] for r in env["registry"].history()] == ["PROMOTE", "REJECT"]


def test_candidate_that_beats_a_poor_incumbent_is_promoted_and_actually_serves(bars, env):
    dataset = make_dataset(bars)
    registry = env["registry"]
    poor = registry.next_version()
    registry.add_version(
        poor,
        BaseRate(None).fit(dataset.X, dataset.y * 0 + 1),  # always ~0.95 UP: a bad incumbent
        trained_through=bars[-1]["date"],
        data_sha256=None,
        feature_columns=list(dataset.X.columns),
    )
    registry.promote(poor, {"note": "deliberately poor incumbent"})

    result = cycle(bars, env, gate=GateConfig(max_baseline_excess=0.05))

    assert result.decision == "promoted"
    assert registry.current()["version"] == result.version != poor
    assert registry.current()["history"] == [poor, result.version]
    served = registry.load_current()[0].predict_up(dataset.X.iloc[:5])
    assert not np.allclose(served, 0.95)  # the incumbent's behaviour is gone


def test_too_little_data_blocks_training_and_changes_nothing(env):
    result = cycle(generate_bars(150), env)

    assert result.decision == "blocked"
    assert env["registry"].current() is None
    assert [r["action"] for r in env["registry"].history()] == ["BLOCKED"]


def test_holdout_comparison_trains_only_on_rows_before_the_holdout(bars):
    dataset = make_dataset(bars)

    measured = compare_on_holdout(dataset, BaseRate, None, holdout_rows=100)

    assert measured["n_eval"] == 100
    assert measured["train_cutoff"] <= dataset.X.index[-100]
    assert measured["incumbent_brier"] is None


def test_mlflow_run_records_parameters_metrics_tags_and_artifacts(bars, env):
    result = cycle(bars, env, dvc_md5="42b763422347afac23e5491c4f9b03a7", trigger="manual")

    client = mlflow.tracking.MlflowClient(env["tracking_uri"])
    run = client.get_run(result.mlflow_run_id)
    assert run.data.params["candidate"] == FACTORY
    assert run.data.params["dvc_md5"] == "42b763422347afac23e5491c4f9b03a7"
    assert run.data.params["trigger"] == "manual"
    assert len(run.data.params["data_sha256"]) == 64
    assert "candidate_brier" in run.data.metrics
    assert run.data.tags["decision"] == "promoted"
    assert run.data.tags["model_version"] == "nvda-v1"
    names = {a.path for a in client.list_artifacts(result.mlflow_run_id)}
    assert {"model.joblib", "model.json", "gate_decision.json"} <= names


def test_rejected_run_is_also_tracked_without_a_model_artifact(bars, env):
    cycle(bars, env)
    result = cycle(bars, env, gate=GateConfig(min_improvement=0.05, max_baseline_excess=0.05))

    client = mlflow.tracking.MlflowClient(env["tracking_uri"])
    run = client.get_run(result.mlflow_run_id)
    assert run.data.tags["decision"] == "rejected"
    names = {a.path for a in client.list_artifacts(result.mlflow_run_id)}
    assert "gate_decision.json" in names
    assert "model.joblib" not in names


def test_promotion_record_links_the_mlflow_run(bars, env):
    result = cycle(bars, env)

    record = env["registry"].history()[-1]
    assert record["mlflow_run_id"] == result.mlflow_run_id
    assert record["candidate_version"] == result.version
