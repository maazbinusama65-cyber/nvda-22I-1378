"""Whole-session rehearsal against the mock: faults, malformed rows, a corrected bar, a regime shift, a crash."""
import pytest

from nvda.agent.evidence import EvidenceWorker
from nvda.agent.ports import DriftResult
from nvda.mock_market.market import Scenario

from .conftest import SimulatedCrash, make_market, make_stack


class ShiftDetector:
    """Test double: flags drift once recent volatility doubles (a stand-in for Phase 5's detector)."""

    def check(self, bars, matured):
        import numpy as np

        closes = np.array([b["close"] for b in bars])
        r = np.diff(np.log(closes))
        recent, ref = r[-5:].std(), r[-60:-5].std()
        ratio = float(recent / ref) if ref else 0.0
        return DriftResult(ratio > 1.5, ratio, 1.5, "last5-vs-prev55", "feature", {})


class DieOnce:
    def __init__(self, inner, on_event):
        self.inner, self.on_event, self.armed = inner, on_event, True

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def post_prediction(self, payload):
        if self.armed and payload["event_id"] == self.on_event:
            self.armed = False
            raise SimulatedCrash()
        return self.inner.post_prediction(payload)


@pytest.mark.parametrize("crash_event", ["evt-0003"])
def test_full_session_exactly_one_accepted_decision_per_event(tmp_path, trained_registry, crash_event):
    n = 8
    scenario = Scenario(
        malformed={1: ["negative_volume"], 4: ["null_close"]},
        faults={"/v1/predictions": [(503, None), (429, 1)], "/v1/agent-events": [(503, None)] * 2,
                "/v1/session": [(503, None)]},
    )
    market = make_market(events=n, scenario=scenario, shift_after=3)
    holder = {}
    stack = make_stack(tmp_path, market, trained_registry, drift=ShiftDetector(), wrap=lambda s: holder.setdefault("w", DieOnce(s, crash_event)))

    market.release_next()
    for index in range(n):
        if index:
            market.release_next()
        try:
            stack.agent.poll_once()
            stack.agent.poll_once()  # duplicate poll of the same event
        except SimulatedCrash:
            stack.store.close()  # process died mid-event; restart on the same volumes
            stack = make_stack(tmp_path, market, trained_registry, drift=ShiftDetector(), wrap=None)
            stack.agent.poll_once()
    market.release_next()  # past the last event -> FINISHED
    assert stack.agent.poll_once().finished

    assert holder["w"].armed is False  # the crash really happened
    assert len(market.predictions) == n
    rows = {e: stack.store.get_decision(stack.agent.session_id, e) for e in market.predictions}
    for event_id, held in market.predictions.items():
        assert rows[event_id]["status"] == "ACCEPTED"
        assert rows[event_id]["payload"] == held["payload"]  # what we stored is what the server accepted
        assert rows[event_id]["receipt"] == held["receipt"]
    statuses = {e: p["payload"]["reason_code"] for e, p in market.predictions.items()}
    assert statuses["evt-0002"] == "INVALID_DATA" and statuses["evt-0005"] == "INVALID_DATA"
    assert statuses["evt-0001"] == "OK" and statuses["evt-0008"] in {"OK", "DRIFT_UNSAFE"}
    assert any(p["payload"]["drift_detected"] for p in market.predictions.values())  # the shift was noticed

    worker = EvidenceWorker(stack.source, stack.store, stack.logs)
    for _ in range(5):
        worker.drain_once()
    assert stack.store.count_evidence("mock-session", "PENDING") == 0
    drift_events = {e["payload"]["event_id"] for e in market.evidence.values() if e["payload"]["action"] == "DRIFT_CHECK"}
    assert drift_events == {f"evt-{i:04d}" for i in range(1, n + 1)}  # DRIFT_CHECK evidence for every processed event
    assert any(e["payload"]["action"] == "VALIDATE" for e in market.evidence.values())
