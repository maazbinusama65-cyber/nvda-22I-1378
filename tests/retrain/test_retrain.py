"""Detection -> automatic retrain -> gate -> serving model, plus rejection, blocking, failure, dedupe."""
import json
import threading

import pytest

pytest.importorskip("mlflow")

from nvda.agent.ports import DriftResult, RetrainOutcome
from nvda.data.synth import generate_bars, shifted_continuation
from nvda.drift import DriftDetector
from nvda.model.gate import GateConfig
from nvda.model.lifecycle import run_training_cycle
from nvda.model.registry import ModelRegistry
from nvda.retrain import RETRAIN_LOG, RetrainController

# Synthetic labels are noise, so noise decides tiny Brier gaps; tests that need a fixed outcome
# relax only the noise-sensitive criteria (the frozen gate itself is tested in test_gate.py).
LENIENT = GateConfig(min_improvement=0.0, max_baseline_excess=0.05)
IMPOSSIBLE = GateConfig(min_improvement=0.05, max_baseline_excess=0.05)
ALERT = DriftResult(True, 1.0, 0.25, "w", "feature", {})
QUIET = DriftResult(False, 0.0, 0.25, "w", "none", {})


@pytest.fixture()
def registry(tmp_path):
    return ModelRegistry(tmp_path / "registry")


@pytest.fixture()
def tracking_uri(tmp_path):
    return (tmp_path / "mlruns").as_uri()


def controller(registry, tracking_uri, gate=LENIENT, **kwargs):
    return RetrainController(registry, tracking_uri=tracking_uri, gate=gate, **kwargs)


def seed_incumbent(registry, tracking_uri, bars):
    result = run_training_cycle(
        bars, registry=registry, factory_name="shrunk_c0.01_l0.25", tracking_uri=tracking_uri,
        experiment="seed", gate=LENIENT,
    )
    assert result.decision == "promoted"
    return result.version


def shifted_history():
    base = generate_bars(700)
    return base, base + shifted_continuation(base[-1], 200)


def test_detected_shift_triggers_retrain_and_candidate_becomes_the_serving_model(registry, tracking_uri):
    base, bars = shifted_history()
    v1 = seed_incumbent(registry, tracking_uri, base)
    ctl = controller(registry, tracking_uri)

    # The reference window is only clean early in a shift, so detection runs on the first 70 shifted
    # sessions; the retrain it triggers then uses the data available when the worker starts (200).
    verdict = DriftDetector().check(bars[: len(base) + 70], [])
    assert verdict.detected  # the regime shift is seen first ...
    future = ctl.handle_drift(verdict, evidence_id="ev-1", bars=bars)  # ... and starts a retrain by itself
    outcome = future.result(timeout=120)

    assert outcome.outcome == "promoted" and outcome.version == "nvda-v2" != v1
    model, manifest = registry.load_current()  # what is ACTUALLY served now
    assert manifest["model_version"] == "nvda-v2"
    assert manifest["trained_through"] > base[-1]["date"]  # it learned from the shifted data
    record = ctl.records[-1]
    assert record["trigger_evidence_id"] == "ev-1" and record["deployed"] is True
    assert record["incumbent_version_before"] == v1 and record["serving_version_after"] == "nvda-v2"
    assert len(record["data_sha256"]) == 64 and record["label_cutoff"] and record["mlflow_run_id"]
    assert record["candidate_brier"] is not None and record["incumbent_brier"] is not None
    assert "drift:ev-1" in {e.get("trigger") for e in registry.history()}
    assert json.loads((registry.root / RETRAIN_LOG).read_text().splitlines()[-1])["outcome"] == "promoted"
    ctl.shutdown()


def test_rejected_candidate_leaves_the_incumbent_untouched(registry, tracking_uri):
    base, bars = shifted_history()
    seed_incumbent(registry, tracking_uri, base)
    before = registry.current()
    ctl = controller(registry, tracking_uri, gate=IMPOSSIBLE)

    outcome = ctl.handle_drift(ALERT, evidence_id="ev-r", bars=bars).result(timeout=120)

    assert outcome.outcome == "rejected" and outcome.version is None
    assert "NO_IMPROVEMENT" in outcome.reasons
    assert registry.current() == before  # same version, same pinned hash, same timestamp
    assert registry.load_current()[1]["model_version"] == "nvda-v1"
    assert ctl.records[-1]["deployed"] is False
    assert ctl.records[-1]["serving_version_after"] == "nvda-v1"
    ctl.shutdown()


def test_blocked_when_data_insufficient_then_resumes_automatically(registry, tracking_uri):
    short = generate_bars(300)
    longer = generate_bars(700)
    ctl = controller(registry, tracking_uri)

    first = ctl.handle_drift(ALERT, evidence_id="ev-b", bars=short).result(timeout=120)
    assert first.outcome == "blocked" and "INSUFFICIENT_TRAIN_ROWS" in first.reasons
    assert [e["action"] for e in registry.history()] == ["BLOCKED"]
    assert registry.current() is None
    assert ctl.blocked_evidence_id == "ev-b"

    assert ctl.handle_drift(ALERT, evidence_id="ev-b2", bars=short) is None  # still not enough: stay blocked
    resumed = ctl.handle_drift(ALERT, evidence_id="ev-b3", bars=longer)  # same alert, data has matured
    assert resumed is not None
    outcome = resumed.result(timeout=120)

    assert outcome.outcome == "promoted"
    assert registry.load_current()[1]["model_version"] == outcome.version
    assert ctl.blocked_evidence_id is None
    assert ctl.records[-1]["resumed_after_block"] is True
    assert ctl.records[-1]["trigger_evidence_id"] == "ev-b"  # the original alert, not a new trigger
    ctl.shutdown()


def test_failed_training_is_reported_and_the_incumbent_keeps_serving(registry, tracking_uri):
    base, bars = shifted_history()
    seed_incumbent(registry, tracking_uri, base)
    before = registry.current()

    def explode(*args, **kwargs):
        raise RuntimeError("disk full")

    ctl = controller(registry, tracking_uri, train_fn=explode)
    outcome = ctl.request(trigger_evidence_id="ev-f", bars=bars)

    assert outcome.outcome == "failed" and "disk full" in outcome.reasons[0]
    assert registry.current() == before
    record = ctl.records[-1]
    assert record["outcome"] == "failed" and record["deployed"] is False and "disk full" in record["error"]
    ctl.shutdown()


def test_same_ongoing_alert_is_not_a_new_trigger_but_a_new_episode_is(registry, tracking_uri):
    calls = []

    def fake_cycle(bars, **kwargs):
        calls.append(kwargs["trigger"])
        from nvda.model.lifecycle import CycleResult

        return CycleResult("rejected", None, ("NO_IMPROVEMENT",), "run", {"train_cutoff": "x"})

    ctl = controller(registry, tracking_uri, train_fn=fake_cycle)
    bars = generate_bars(400)

    ctl.handle_drift(ALERT, evidence_id="e1", bars=bars).result(timeout=30)
    assert ctl.handle_drift(ALERT, evidence_id="e2", bars=bars) is None  # same alert persists
    assert ctl.handle_drift(ALERT, evidence_id="e3", bars=bars) is None
    assert ctl.handle_drift(QUIET, evidence_id="e4", bars=bars) is None  # alert clears
    ctl.handle_drift(ALERT, evidence_id="e5", bars=bars).result(timeout=30)  # a genuinely new alert

    assert calls == ["drift:e1", "drift:e5"]
    ctl.shutdown()


def test_repeated_evidence_id_and_inflight_requests_do_not_retrain_twice(registry, tracking_uri):
    gate_open, calls = threading.Event(), []

    def slow_cycle(bars, **kwargs):
        calls.append(1)
        gate_open.wait(10)
        from nvda.model.lifecycle import CycleResult

        return CycleResult("rejected", None, ("NO_IMPROVEMENT",), "run", {})

    ctl = controller(registry, tracking_uri, train_fn=slow_cycle)
    bars = generate_bars(400)

    first = ctl.start(trigger_evidence_id="same", bars=bars)
    second = ctl.start(trigger_evidence_id="other", bars=bars)  # busy: joins the running retrain
    assert second is first
    gate_open.set()
    first.result(timeout=30)
    again = ctl.start(trigger_evidence_id="same", bars=bars)
    assert again.result(timeout=30) == first.result()
    assert len(calls) == 1
    ctl.shutdown()


def test_training_runs_off_the_polling_path(registry, tracking_uri):
    release, started = threading.Event(), threading.Event()

    def slow_cycle(bars, **kwargs):
        started.set()
        release.wait(10)
        from nvda.model.lifecycle import CycleResult

        return CycleResult("rejected", None, ("NO_IMPROVEMENT",), "run", {})

    ctl = controller(registry, tracking_uri, train_fn=slow_cycle)
    future = ctl.handle_drift(ALERT, evidence_id="slow", bars=generate_bars(400))  # returns immediately
    assert started.wait(10) and not future.done() and ctl.is_training()
    assert ctl.handle_drift(ALERT, evidence_id="slow2", bars=generate_bars(400)) is None  # polling stays cheap
    release.set()
    assert future.result(timeout=30).outcome == "rejected"
    assert not ctl.is_training()
    ctl.shutdown()


def test_training_uses_a_frozen_copy_of_the_bars(registry, tracking_uri):
    seen = {}

    def fake_cycle(bars, **kwargs):
        seen["n"] = len(bars)
        from nvda.model.lifecycle import CycleResult

        return CycleResult("rejected", None, ("X",), "run", {})

    ctl = controller(registry, tracking_uri, train_fn=fake_cycle)
    bars = generate_bars(400)
    future = ctl.start(trigger_evidence_id="c", bars=bars)
    bars.clear()
    future.result(timeout=30)
    assert seen["n"] == 400
    ctl.shutdown()


def test_resume_if_ready_without_a_blocked_attempt_is_a_noop(registry, tracking_uri):
    ctl = controller(registry, tracking_uri)
    assert ctl.resume_if_ready(generate_bars(700)) is None
    assert isinstance(RetrainOutcome("failed"), RetrainOutcome)
    ctl.shutdown()


def test_request_while_blocked_does_not_spam_blocked_records_then_resumes(registry, tracking_uri):
    ctl = controller(registry, tracking_uri)
    short, longer = generate_bars(300), generate_bars(700)

    assert ctl.request(trigger_evidence_id="ev-p", bars=short).outcome == "blocked"
    assert ctl.request(trigger_evidence_id="ev-p", bars=short).outcome == "blocked"  # agent re-asks each event
    assert [e["action"] for e in registry.history()] == ["BLOCKED"]  # still exactly one record

    outcome = ctl.request(trigger_evidence_id="ev-p", bars=longer)
    assert outcome.outcome == "promoted" and ctl.records[-1]["resumed_after_block"] is True
    ctl.shutdown()
