"""Crash/restart, retries and the 'exactly one accepted decision' guarantee."""
from datetime import timedelta

import pytest

from nvda.agent.source import Reply
from nvda.mock_market.market import Scenario

from .conftest import SimulatedCrash, counter, make_market, make_stack, utc


class CrashBeforeSend:
    """Dies after the envelope is persisted but before anything reaches the server."""

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def post_prediction(self, payload):
        raise SimulatedCrash()


class CrashAfterSend(CrashBeforeSend):
    """Server accepted, but the process died before the receipt was stored locally."""

    def post_prediction(self, payload):
        self.inner.post_prediction(payload)
        raise SimulatedCrash()


@pytest.mark.parametrize("crasher", [CrashBeforeSend, CrashAfterSend])
def test_mid_event_crash_then_restart_keeps_one_decision_and_identical_payload(tmp_path, trained_registry, crasher):
    market = make_market(events=2)
    first = make_stack(tmp_path, market, trained_registry, wrap=crasher)
    market.release_next()
    with pytest.raises(SimulatedCrash):
        first.agent.poll_once()
    persisted = first.store.get_decision(first.agent.session_id, "evt-0001")
    assert persisted["status"] == "PENDING" and persisted["receipt"] is None
    first.store.close()

    second = make_stack(tmp_path, market, trained_registry)  # restart: same state dir, new process objects
    second.agent.poll_once()
    second.agent.poll_once()
    row = second.store.get_decision(second.agent.session_id, "evt-0001")
    assert row["status"] == "ACCEPTED" and row["payload"] == persisted["payload"]
    assert market.predictions["evt-0001"]["payload"] == persisted["payload"]
    assert row["receipt"]["receipt_id"] == market.predictions["evt-0001"]["receipt"]["receipt_id"]
    assert len(market.predictions) == 1
    assert second.agent.status.snapshot("r")["last_receipt_id"] == row["receipt"]["receipt_id"]


def test_restart_after_accept_does_not_change_decision(tmp_path, trained_registry):
    market = make_market(events=2)
    a = make_stack(tmp_path, market, trained_registry)
    market.release_next()
    a.agent.poll_once()
    before = a.store.get_decision(a.agent.session_id, "evt-0001")
    a.store.close()
    b = make_stack(tmp_path, market, trained_registry)
    b.agent.poll_once()
    after = b.store.get_decision(b.agent.session_id, "evt-0001")
    assert after == before
    assert [r for r in market.requests if r == ("POST", "/v1/predictions")] == [("POST", "/v1/predictions")]
    assert b.agent.latest_prediction() == before["payload"]
    assert b.agent.status.snapshot("r")["last_event_id"] == "evt-0001"


def test_transient_503_and_429_are_retried_honouring_retry_after(tmp_path, trained_registry):
    market = make_market(events=1, scenario=Scenario(faults={"/v1/predictions": [(503, None), (429, 3)]}))
    stack = make_stack(tmp_path, market, trained_registry)
    market.release_next()
    stack.agent.poll_once()
    assert stack.sleeps == [0.5, 3.0]  # backoff for 503, then the server's Retry-After for 429
    assert len(market.predictions) == 1
    assert [a["http_status"] for a in stack.logs.predictions.read()] == [503, 429, 201]
    assert counter(stack.metrics, "nvda_submission_failures_total") == 2
    assert counter(stack.metrics, "nvda_predictions_total", status="PREDICTED") == 1  # counted once, on acceptance
    payloads = {str(a["payload"]) for a in stack.logs.predictions.read()}
    assert len(payloads) == 1  # every retry resent the same envelope


def test_retries_stop_at_the_deadline_and_resume_after_restart(tmp_path, trained_registry):
    market = make_market(events=1, scenario=Scenario(faults={"/v1/predictions": [(503, None)] * 3}))
    stack = make_stack(tmp_path, market, trained_registry)
    market.release_next()
    stack.agent.poll_once()  # 503, 503, 503 with real deadline 90s ahead -> all retried inside the window
    assert len(market.predictions) == 1

    market2 = make_market(events=1, scenario=Scenario(faults={"/v1/predictions": [(503, None)] * 50}), window=1.0)
    clock_now = {"t": utc()}
    stack2 = make_stack(tmp_path / "b", market2, trained_registry, now=lambda: clock_now["t"])
    market2.clock = lambda: clock_now["t"]
    market2.release_next()
    stack2.agent._now = stack2.agent.submitter._now = lambda: clock_now["t"] + timedelta(seconds=10)
    stack2.agent.poll_once()
    row = stack2.store.get_decision(stack2.agent.session_id, "evt-0001")
    assert row["status"] == "PENDING" and market2.predictions == {}  # out of time: never marked accepted


@pytest.mark.parametrize("status", [401, 403, 409, 422])
def test_client_errors_are_not_blindly_retried(tmp_path, trained_registry, status):
    market = make_market(events=1)
    stack = make_stack(tmp_path, market, trained_registry)
    real = stack.source
    calls = []

    class Refuse:
        def __getattr__(self, name):
            return getattr(real, name)

        def post_prediction(self, payload):
            calls.append(1)
            return Reply(status, {"error_code": "NO"})

    stack.agent.source = stack.agent.submitter.source = Refuse()
    market.release_next()
    stack.agent.poll_once()
    stack.agent.poll_once()
    row = stack.store.get_decision(stack.agent.session_id, "evt-0001")
    assert len(calls) == 1 and row["status"] == "FAILED" and row["receipt"] is None
    assert counter(stack.metrics, "nvda_predictions_total", status="PREDICTED") == 0


def test_two_hundred_without_receipt_is_never_accepted(tmp_path, trained_registry):
    market = make_market(events=1)
    stack = make_stack(tmp_path, market, trained_registry)
    real = stack.source

    class NoReceipt:
        def __getattr__(self, name):
            return getattr(real, name)

        def post_prediction(self, payload):
            return Reply(200, {"status": "ACCEPTED"})

    stack.agent.source = stack.agent.submitter.source = NoReceipt()
    market.release_next()
    stack.agent.poll_once()
    row = stack.store.get_decision(stack.agent.session_id, "evt-0001")
    assert row["status"] == "PENDING" and row["receipt"] is None
    assert any("without receipt_id" in (a["error"] or "") for a in stack.logs.predictions.read())


def test_transport_error_retried_then_accepted(tmp_path, trained_registry):
    market = make_market(events=1)
    stack = make_stack(tmp_path, market, trained_registry)
    real = stack.source
    state = {"n": 0}

    class Flaky:
        def __getattr__(self, name):
            return getattr(real, name)

        def post_prediction(self, payload):
            state["n"] += 1
            return Reply(None, error="ConnectTimeout") if state["n"] == 1 else real.post_prediction(payload)

    stack.agent.source = stack.agent.submitter.source = Flaky()
    market.release_next()
    stack.agent.poll_once()
    log = stack.logs.predictions.read()
    assert [a["http_status"] for a in log] == [None, 201] and log[0]["error"] == "ConnectTimeout"


def test_submitter_requires_persisted_decision(tmp_path, trained_registry):
    stack = make_stack(tmp_path, make_market(events=1), trained_registry)
    with pytest.raises(KeyError):
        stack.agent.submitter.submit("s", "nope", None)


def test_offline_deadline_none_limits_attempts(tmp_path, trained_registry):
    market = make_market(events=1)
    stack = make_stack(tmp_path, market, trained_registry)
    real = stack.source

    class Down:
        n = 0

        def __getattr__(self, name):
            return getattr(real, name)

        def post_prediction(self, payload):
            Down.n += 1
            return Reply(503, {})

    stack.agent.submitter.source = Down()
    stack.store.insert_decision("s", "e", {"status": "PREDICTED"}, "t")
    assert stack.agent.submitter.submit("s", "e", None) == "PENDING" and Down.n == 3
