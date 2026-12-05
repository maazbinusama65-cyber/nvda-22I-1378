"""Estimators, persistence and hash-verified reload."""
import json

import numpy as np
import pytest

from nvda.data.synth import generate_bars
from nvda.features import make_dataset
from nvda.model.candidates import candidates
from nvda.model.estimators import BaseRate, ShrunkLogistic
from nvda.model.persist import ModelIntegrityError, load_model, save_model


@pytest.fixture(scope="module")
def dataset():
    return make_dataset(generate_bars(400))


def test_every_candidate_returns_valid_probabilities_deterministically(dataset):
    X_train, y_train = dataset.X.iloc[:250], dataset.y.iloc[:250]
    X_test = dataset.X.iloc[250:300]

    for name, (_, factory) in candidates().items():
        first = factory().fit(X_train, y_train).predict_up(X_test)
        second = factory().fit(X_train, y_train).predict_up(X_test)

        assert first.shape == (50,), name
        assert np.isfinite(first).all(), name
        assert ((first >= 0.0) & (first <= 1.0)).all(), name
        np.testing.assert_array_equal(first, second, err_msg=name)


def test_candidate_registry_orders_by_complexity(dataset):
    registry = candidates()

    assert registry["base_rate_60"][0] < registry["logistic_c0.1"][0] < registry["boosted"][0]
    assert len(registry) >= 8


def test_base_rate_uses_the_trailing_window_and_clips(dataset):
    y = dataset.y.iloc[:200].copy()
    y.iloc[-60:] = 1.0

    model = BaseRate(window=60).fit(dataset.X.iloc[:200], y)

    np.testing.assert_allclose(model.predict_up(dataset.X.iloc[200:203]), 0.95)


def test_fully_shrunk_logistic_equals_the_base_rate(dataset):
    X_train, y_train = dataset.X.iloc[:250], dataset.y.iloc[:250]
    base = BaseRate(window=None).fit(X_train, y_train).predict_up(dataset.X.iloc[250:260])

    shrunk = ShrunkLogistic(C=0.1, lam=0.0).fit(X_train, y_train).predict_up(dataset.X.iloc[250:260])

    np.testing.assert_allclose(shrunk, base)


def test_saved_model_reloads_with_identical_predictions_and_manifest(dataset, tmp_path):
    model = candidates()["logistic_c0.1"][1]().fit(dataset.X.iloc[:300], dataset.y.iloc[:300])
    path = tmp_path / "model.joblib"

    manifest = save_model(
        model,
        path,
        model_version="nvda-test-1",
        trained_through="2020-01-02",
        data_sha256="a" * 64,
        feature_columns=list(dataset.X.columns),
        extra={"note": "unit test"},
    )
    reloaded = load_model(path)

    np.testing.assert_array_equal(
        model.predict_up(dataset.X.iloc[300:]), reloaded.predict_up(dataset.X.iloc[300:])
    )
    sidecar = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar == manifest
    assert len(manifest["model_sha256"]) == 64
    assert manifest["model_version"] == "nvda-test-1"
    assert manifest["trained_through"] == "2020-01-02"
    assert manifest["feature_columns"] == list(dataset.X.columns)


def test_tampered_model_file_is_refused(dataset, tmp_path):
    model = BaseRate(60).fit(dataset.X.iloc[:100], dataset.y.iloc[:100])
    path = tmp_path / "model.joblib"
    save_model(model, path, model_version="v", trained_through="2020-01-02", data_sha256=None, feature_columns=[])

    path.write_bytes(path.read_bytes() + b"x")

    with pytest.raises(ModelIntegrityError):
        load_model(path)


def test_pinned_hash_defeats_a_replaced_model_with_a_rewritten_manifest(dataset, tmp_path):
    original = BaseRate(60).fit(dataset.X.iloc[:100], dataset.y.iloc[:100])
    path = tmp_path / "model.joblib"
    pinned = save_model(
        original, path, model_version="v", trained_through="2020-01-02", data_sha256=None, feature_columns=[]
    )["model_sha256"]

    # Attacker swaps the model *and* rewrites the sidecar so the manifest still agrees.
    save_model(BaseRate(None), path, model_version="v", trained_through="2020-01-02", data_sha256=None, feature_columns=[])

    load_model(path)  # manifest alone is satisfied...
    with pytest.raises(ModelIntegrityError, match="pinned"):
        load_model(path, expected_sha256=pinned)  # ...the pinned hash is not


def test_missing_manifest_is_refused(dataset, tmp_path):
    model = BaseRate(60).fit(dataset.X.iloc[:100], dataset.y.iloc[:100])
    path = tmp_path / "model.joblib"
    save_model(model, path, model_version="v", trained_through="2020-01-02", data_sha256=None, feature_columns=[])
    path.with_suffix(".json").unlink()

    with pytest.raises(ModelIntegrityError):
        load_model(path)
