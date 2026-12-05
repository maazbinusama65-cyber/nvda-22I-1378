"""Phase 5 plugged into the Phase 4 agent over the mock market: shift -> detection -> retrain -> serving."""
import json
import shutil

import pytest

pytest.importorskip("mlflow")

from nvda.agent.runtime import Runtime, load_plugin
from nvda.agent.serving import SERVING_CANDIDATE
from nvda.config import Config
from nvda.drift import DriftDetector
from nvda.features import FEATURE_COLUMNS, make_dataset
from nvda.mock_market.scenarios import build_bars
from nvda.mock_market.transport import BASE_URL
from nvda.model.candidates import candidates
from nvda.model.gate import GateConfig
from nvda.model.registry import ModelRegistry
from nvda.retrain import RetrainController

from .conftest import counter, make_market, make_stack

WARMUP, EVENTS = 400, 75
# Plumbing tests: the synthetic labels are noise, so the gate is forced open or shut; its real
# thresholds are covered in tests/ml/test_gate.py and tests/retrain.
OPEN_GATE = GateConfig(min_improvement=-1.0, max_baseline_excess=1.0)
SHUT_GATE = GateConfig(min_improvement=0.05, max_baseline_excess=0.05)


@pytest.fixture()
def registry_src(tmp_path):
    """An incumbent (nvda-v1) trained on the calm warm-up history only."""
    root = tmp_path / "seed" / "registry"
    warmup = build_bars(warmup_rows=WARMUP, n_events=EVENTS, shift_after=0)[:WARMUP]
    ds = make_dataset(warmup)
    registry = ModelRegistry(root)
    model = candidates()[SERVING_CANDIDATE][1]().fit(ds.X, ds.y)
    registry.add_version("nvda-v1", model, trained_through=str(ds.label_dates.max()), data_sha256="0" * 64,
                         feature_columns=list(FEATURE_COLUMNS))
    registry.promote("nvda-v1", {"decision": {}})
    return root


def run_shifted_session(tmp_path, registry_src, gate):
    market = make_market(warmup=WARMUP, events=EVENTS, shift_after=0)  # every released session is shifted
    cfg_probe = Config.from_env({"ROLL_NO": "22I-0000", "DATA_MODE": "replay", "MARKET_API_URL": BASE_URL,
                                 "MARKET_API_TOKEN": "tok", "SESSION_ID": "mock-session",
                                 "EVIDENCE_PATH": str(tmp_path / "evidence"), "STATE_DIR": str(tmp_path / "state")})
    shutil.copytree(registry_src, cfg_probe.registry_dir)
    controller = RetrainController(ModelRegistry(cfg_probe.registry_dir), tracking_uri=(tmp_path / "mlruns").as_uri(),
                                   gate=gate)
    stack = make_stack(tmp_path, market, None, drift=DriftDetector(), retrainer=controller)
    gauge_seen = []
    for _ in range(EVENTS):
        market.release_next()
        stack.agent.poll_once()
        gauge_seen.append(counter(stack.metrics, "nvda_drift_detected"))
    controller.shutdown()
    return stack, controller, cfg_probe, max(gauge_seen)


def test_shift_triggers_detection_and_a_promoted_model_that_is_actually_served(tmp_path, registry_src):
    stack, controller, cfg, gauge_peak = run_shifted_session(tmp_path, registry_src, OPEN_GATE)

    assert gauge_peak == 1.0  # nvda_drift_detected followed the detector
    first = controller.records[0]
    assert first["outcome"] == "promoted" and first["trigger_evidence_id"]
    assert counter(stack.metrics, "nvda_model_retrains_total", outcome="promoted") >= 1
    registry = ModelRegistry(cfg.registry_dir)
    _, manifest = registry.load_current()
    assert manifest["model_version"] != "nvda-v1"
    assert stack.serving.loaded.version == manifest["model_version"]  # the agent hot-swapped to it
    actions = [(e["action"], e["outcome"]) for e in stack.logs.agent_events.read()]
    assert ("RETRAIN_REQUESTED", "REQUESTED") in actions and ("PROMOTE", "SERVING") in actions
    assert any(p["payload"]["model_version"] == manifest["model_version"] for p in stack.market.predictions.values())


def test_shift_triggers_a_rejection_and_the_incumbent_is_untouched(tmp_path, registry_src):
    before = json.loads((registry_src / "current.json").read_text())
    stack, controller, cfg, gauge_peak = run_shifted_session(tmp_path, registry_src, SHUT_GATE)

    assert gauge_peak == 1.0
    assert controller.records and all(r["outcome"] == "rejected" for r in controller.records)
    assert counter(stack.metrics, "nvda_model_retrains_total", outcome="rejected") >= 1
    assert counter(stack.metrics, "nvda_model_retrains_total", outcome="promoted") == 0
    after = json.loads((cfg.registry_dir / "current.json").read_text())
    assert after["version"] == before["version"] and after["model_sha256"] == before["model_sha256"]
    assert stack.serving.loaded.version == "nvda-v1"
    actions = [(e["action"], e["outcome"]) for e in stack.logs.agent_events.read()]
    assert ("REJECT", "INCUMBENT_KEPT") in actions


def test_runtime_picks_up_the_real_phase5_plugins(tmp_path):
    cfg = Config.from_env({"ROLL_NO": "22I-0000", "DATA_MODE": "replay", "MARKET_API_URL": BASE_URL,
                           "MARKET_API_TOKEN": "tok", "SESSION_ID": "s", "EVIDENCE_PATH": str(tmp_path / "e"),
                           "STATE_DIR": str(tmp_path / "state")})
    runtime = Runtime(cfg, autostart=False)
    assert isinstance(runtime.drift_checker, DriftDetector)
    assert isinstance(runtime.retrainer, RetrainController)
    runtime.retrainer.shutdown()
    runtime.store.close()
    assert isinstance(load_plugin("nvda.drift", "DriftDetector"), DriftDetector)
