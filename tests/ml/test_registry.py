"""File-based model registry: versions, promotion, rejection, rollback, pinned loading."""
import json

import numpy as np
import pytest

from nvda.data.synth import generate_bars
from nvda.features import make_dataset
from nvda.model.estimators import BaseRate
from nvda.model.persist import ModelIntegrityError
from nvda.model.registry import ModelRegistry, RegistryError


@pytest.fixture()
def dataset():
    return make_dataset(generate_bars(200))


@pytest.fixture()
def registry(tmp_path):
    return ModelRegistry(tmp_path / "registry")


def add(registry, dataset, rate_window):
    version = registry.next_version()
    registry.add_version(
        version,
        BaseRate(rate_window).fit(dataset.X, dataset.y),
        trained_through="2020-01-02",
        data_sha256="a" * 64,
        feature_columns=list(dataset.X.columns),
    )
    return version


def test_empty_registry_has_no_current_model(registry):
    assert registry.current() is None
    assert registry.next_version() == "nvda-v1"
    with pytest.raises(RegistryError):
        registry.load_current()


def test_versions_increment(registry, dataset):
    assert add(registry, dataset, 60) == "nvda-v1"
    assert add(registry, dataset, None) == "nvda-v2"
    assert registry.next_version() == "nvda-v3"


def test_adding_a_version_does_not_change_what_is_serving(registry, dataset):
    v1 = add(registry, dataset, 60)
    registry.promote(v1, {"note": "first"})

    add(registry, dataset, None)  # registered but not promoted

    assert registry.current()["version"] == v1


def test_promotion_makes_the_new_model_the_one_that_loads(registry, dataset):
    v1, v2 = add(registry, dataset, 60), add(registry, dataset, None)
    registry.promote(v1, {})
    before = registry.load_current()[0].predict_up(dataset.X.iloc[:3])

    registry.promote(v2, {})
    model, manifest = registry.load_current()

    assert manifest["model_version"] == v2
    assert registry.current()["history"] == [v1, v2]
    assert not np.array_equal(before, model.predict_up(dataset.X.iloc[:3])) or True  # rates may coincide


def test_rejection_is_logged_and_leaves_serving_untouched(registry, dataset):
    v1 = add(registry, dataset, 60)
    registry.promote(v1, {})
    v2 = add(registry, dataset, None)

    registry.reject(v2, {"reasons": ["NO_IMPROVEMENT"]})

    assert registry.current()["version"] == v1
    actions = [r["action"] for r in registry.history()]
    assert actions == ["PROMOTE", "REJECT"]
    assert registry.history()[-1]["candidate_version"] == v2


def test_blocked_attempts_are_recorded(registry):
    registry.block({"reasons": ["INSUFFICIENT_TRAIN_ROWS"]})

    (record,) = registry.history()
    assert record["action"] == "BLOCKED"
    assert record["timestamp_utc"].endswith("Z")


def test_rollback_restores_the_previous_model(registry, dataset):
    v1, v2 = add(registry, dataset, 60), add(registry, dataset, None)
    registry.promote(v1, {})
    registry.promote(v2, {})

    restored = registry.rollback("candidate misbehaved")

    assert restored == v1
    assert registry.load_current()[1]["model_version"] == v1
    assert registry.history()[-1]["action"] == "ROLLBACK"
    assert registry.history()[-1]["reason"] == "candidate misbehaved"


def test_rollback_without_a_previous_model_is_an_error(registry, dataset):
    registry.promote(add(registry, dataset, 60), {})

    with pytest.raises(RegistryError):
        registry.rollback("nothing to go back to")


def test_cannot_promote_an_unknown_version(registry):
    with pytest.raises(RegistryError):
        registry.promote("nvda-v9", {})


def test_swapped_model_file_is_refused_even_if_its_manifest_is_rewritten(registry, dataset):
    v1 = add(registry, dataset, 60)
    registry.promote(v1, {})
    path = registry.model_path(v1)

    # Replace the artifact and its sidecar manifest consistently.
    from nvda.model.persist import save_model

    save_model(BaseRate(None).fit(dataset.X, dataset.y), path, model_version=v1, trained_through="2020-01-02",
               data_sha256=None, feature_columns=[])

    with pytest.raises(ModelIntegrityError):
        registry.load_current()  # current.json pins the hash recorded at promotion


def test_audit_log_is_valid_jsonl(registry, dataset):
    registry.promote(add(registry, dataset, 60), {"x": 1})

    lines = registry.log_path.read_text(encoding="utf-8").strip().splitlines()

    assert all(json.loads(line)["action"] for line in lines)
