import json

import pytest

from nvda.agent.source import HttpSource, Reply
from nvda.data.snapshot import canonical_sha256
from nvda.mock_market.market import Scenario
from nvda.mock_market.transport import BASE_URL, mock_transport

from .conftest import SimulatedCrash, TOKEN, counter, make_market, make_stack, run_events


def test_one_accepted_submission_per_event_despite_duplicate_polls(tmp_path, trained_registry):
    market = make_market(events=4)
    stack = make_stack(tmp_path, market, trained_registry)
    stack.agent.poll_once()
    assert stack.store.load_history()  # warm-up history loaded
    run_events(stack, 4)
    assert len(market.predictions) == 4
    assert stack.store.count_decisions(stack.agent.session_id) == 4
    posts = [r for r in market.requests if r == ("POST", "/v1/predictions")]
    assert len(posts) == 4  # duplicate polls never produced a second submission
    assert counter(stack.metrics, "nvda_predictions_total", status="PREDICTED") == 4
    first = next(iter(market.predictions.values()))["payload"]
    assert first["status"] == "PREDICTED" and first["model_version"] == "nvda-v1" and first["reason_code"] == "OK"
    assert first["trained_through"] <= first["as_of"]
    assert first["direction"] == ("UP" if first["probability_up"] > 0.5 else "DOWN")


def test_decision_log_and_receipts_match_server(tmp_path, trained_registry):
    market = make_market(events=2)
    stack = make_stack(tmp_path, market, trained_registry)
    run_events(stack, 2)
    attempts = stack.logs.predictions.read()
    assert [a["http_status"] for a in attempts] == [201, 201]
    for row in attempts:
        assert set(row) >= {"timestamp_utc", "roll_no", "session_id", "event_id", "attempt_no", "payload", "http_status", "receipt", "error"}
        assert TOKEN not in json.dumps(row)
        assert row["receipt"]["receipt_id"] == market.predictions[row["event_id"]]["receipt"]["receipt_id"]
    status = stack.agent.status.snapshot("22I-0000")
    assert status["last_event_id"] == "evt-0002" and status["last_receipt_id"] and status["state"] == "IDLE"


def test_every_agent_event_is_logged_with_spec_fields(tmp_path, trained_registry):
    market = make_market(events=1)
    stack = make_stack(tmp_path, market, trained_registry)
    run_events(stack, 1)
    events = stack.logs.agent_events.read()
    actions = [e["action"] for e in events]
    for a in ("FETCH", "VALIDATE", "DRIFT_CHECK", "PREDICT", "SUBMIT"):
        assert a in actions
    for e in events:
        assert set(e) == {"timestamp_utc", "roll_no", "session_id", "event_id", "action", "outcome", "model_version", "details"}
        assert isinstance(e["details"], dict)


def test_state_machine_order(tmp_path, trained_registry):
    market = make_market(events=1)
    stack = make_stack(tmp_path, market, trained_registry)
    run_events(stack, 1)
    order = [e["action"] for e in stack.logs.agent_events.read() if e["event_id"] == "evt-0001"]
    assert order == ["FETCH", "VALIDATE", "DRIFT_CHECK", "PREDICT", "SUBMIT"]


def test_raw_snapshot_archived_and_hash_matches(tmp_path, trained_registry):
    market = make_market(events=2, scenario=Scenario(malformed={0: ["null_close"]}))
    stack = make_stack(tmp_path, market, trained_registry)
    run_events(stack, 1)
    files = list((tmp_path / "evidence" / "snapshots" / "mock-session").glob("evt-0001-*.json"))
    assert len(files) == 1
    raw = json.loads(files[0].read_text(encoding="utf-8"))
    assert raw["bars"][-1]["close"] is None  # the malformed snapshot is kept untouched
    sha = market.predictions["evt-0001"]["payload"]["data_sha256"]
    assert sha == canonical_sha256(raw["bars"])
    assert sha[:12] in files[0].name


def test_malformed_then_repaired_snapshot(tmp_path, trained_registry):
    market = make_market(events=3, scenario=Scenario(malformed={0: ["null_close"], 1: ["negative_volume"]}))
    stack = make_stack(tmp_path, market, trained_registry)
    run_events(stack, 3)
    got = {k: v["payload"] for k, v in market.predictions.items()}
    assert (got["evt-0001"]["status"], got["evt-0001"]["reason_code"]) == ("ABSTAINED", "INVALID_DATA")
    assert (got["evt-0002"]["status"], got["evt-0002"]["reason_code"]) == ("ABSTAINED", "INVALID_DATA")
    assert got["evt-0003"]["status"] == "PREDICTED"  # clean snapshot after the repair
    assert got["evt-0001"]["direction"] is None and got["evt-0001"]["probability_up"] is None
    assert counter(stack.metrics, "nvda_data_validation_failures_total") == 2
    assert counter(stack.metrics, "nvda_predictions_total", status="ABSTAINED") == 2
    # the corrupted newest bar did not poison history: the repaired snapshot replaced it
    assert all(b["close"] is not None for b in stack.store.load_history())


@pytest.mark.parametrize("kind", ["duplicate_date", "bad_ohlc"])
def test_other_corruptions_abstain_invalid_data(tmp_path, trained_registry, kind):
    market = make_market(events=1, scenario=Scenario(malformed={0: [kind]}))
    stack = make_stack(tmp_path, market, trained_registry)
    run_events(stack, 1)
    assert market.predictions["evt-0001"]["payload"]["reason_code"] == "INVALID_DATA"


def test_old_malformed_row_outside_feature_window_does_not_abstain(tmp_path, trained_registry):
    from nvda.agent.assess import assess
    from nvda.data.validate import validate_records
    from nvda.mock_market.scenarios import build_bars

    bars = build_bars(warmup_rows=200, n_events=1)[:150]
    bars[5] = {**bars[5], "close": None}
    result = validate_records(bars)
    verdict = assess(result, list(result.clean), bars[-1]["date"])
    assert verdict.verdict == "OK"


def test_insufficient_data_abstains(tmp_path, trained_registry):
    market = make_market(warmup=30, events=1)
    stack = make_stack(tmp_path, market, trained_registry)
    run_events(stack, 1)
    p = market.predictions["evt-0001"]["payload"]
    assert (p["status"], p["reason_code"]) == ("ABSTAINED", "INSUFFICIENT_DATA")
    assert p["model_version"] == "nvda-v1"  # model fields filled when a model exists


def test_no_model_and_too_little_to_fit_abstains_model_unavailable(tmp_path):
    market = make_market(warmup=100, events=1)
    stack = make_stack(tmp_path, market, None)
    assert not stack.serving.ready
    run_events(stack, 1)
    p = market.predictions["evt-0001"]["payload"]
    assert (p["status"], p["reason_code"]) == ("ABSTAINED", "MODEL_UNAVAILABLE")
    assert p["model_version"] is None and p["model_sha256"] is None


def test_empty_registry_falls_back_to_model_fitted_on_visible_bars_only(tmp_path):
    market = make_market(warmup=200, events=1)
    stack = make_stack(tmp_path, market, None)
    run_events(stack, 1)
    p = market.predictions["evt-0001"]["payload"]
    assert p["status"] == "PREDICTED" and p["model_version"].startswith("nvda-fb-")
    assert p["trained_through"] <= p["as_of"]
    fallback = stack.logs.agent_events.read()
    assert any(e["outcome"] == "MODEL_GUARD_FALLBACK" for e in fallback)


def test_mismatched_bars_are_discarded_and_repolled(tmp_path, trained_registry):
    market = make_market(events=2)
    stack = make_stack(tmp_path, market, trained_registry)
    real = stack.source

    class Flaky:
        calls = 0

        def __getattr__(self, name):
            return getattr(real, name)

        def get_bars(self, limit):
            r = real.get_bars(limit)
            Flaky.calls += 1
            if Flaky.calls == 1:
                return Reply(200, {**r.body, "event_id": "evt-9999"})
            return r

    stack.agent.source = Flaky()
    market.release_next()
    stack.agent.poll_once()
    mismatches = [e for e in stack.logs.agent_events.read() if e["outcome"] == "MISMATCH"]
    assert len(mismatches) == 1 and "evt-0001" in market.predictions


def test_fetch_gives_up_without_deciding_when_event_keeps_changing(tmp_path, trained_registry):
    market = make_market(events=2)
    stack = make_stack(tmp_path, market, trained_registry)
    real = stack.source

    class Bad:
        def __getattr__(self, name):
            return getattr(real, name)

        def get_bars(self, limit):
            r = real.get_bars(limit)
            return Reply(200, {**r.body, "as_of": "1999-01-01"})

    stack.agent.source = Bad()
    market.release_next()
    stack.agent.poll_once()
    assert market.predictions == {} and stack.store.get_decision(stack.agent.session_id, "evt-0001") is None


def test_session_error_is_logged_and_loop_survives(tmp_path, trained_registry):
    market = make_market(events=1, scenario=Scenario(faults={"/v1/session": [(503, None)]}))
    stack = make_stack(tmp_path, market, trained_registry)
    market.release_next()
    assert stack.agent.poll_once().sleep == 1
    stack.agent.poll_once()
    assert "evt-0001" in market.predictions


def test_unexpected_exception_does_not_kill_poll(tmp_path, trained_registry):
    market = make_market(events=1)
    stack = make_stack(tmp_path, market, trained_registry)
    stack.agent._tool_validate = lambda ctx, c: (_ for _ in ()).throw(RuntimeError("boom"))
    stack.agent._tools["VALIDATE"] = stack.agent._tool_validate
    market.release_next()
    result = stack.agent.poll_once()
    assert result.sleep == 1 and any(e["outcome"] == "POLL_FAILED" for e in stack.logs.agent_events.read())


def test_finished_phase_settles_labels_and_stops(tmp_path, trained_registry):
    seen = {}

    class Spy:
        def check(self, bars, matured):
            seen["matured"] = list(matured)
            from nvda.agent.ports import DriftResult
            return DriftResult(False, 0.1, 0.2, "w", "feature", {})

    market = make_market(events=3)
    stack = make_stack(tmp_path, market, trained_registry, drift=Spy())
    run_events(stack, 3)
    assert len(seen["matured"]) == 2  # events 1 and 2 matured by the time event 3 is processed
    for m in seen["matured"]:
        bars = {b["date"]: b["close"] for b in market.full}
        assert m.outcome_up == int(bars[m.target_date] > bars[m.as_of])
    market.release_next()
    result = stack.agent.poll_once()
    assert result.finished and stack.agent.status.state == "FINISHED"
    assert stack.store.load_history()[-1]["date"] == market.full[market.warmup + 3]["date"]
    assert stack.agent.poll_once().finished  # idempotent


def test_closed_phase_recovers_receipt_but_makes_no_new_decision(tmp_path, trained_registry):
    market = make_market(events=2)
    stack = make_stack(tmp_path, market, trained_registry)
    market.release_next()
    stack.agent.poll_once()
    market.close_event()
    stack.agent.poll_once()
    assert len(market.predictions) == 1 and stack.store.count_decisions(stack.agent.session_id) == 1


def test_offline_source_never_touches_network():
    from nvda.agent.source import OfflineSource
    from nvda.mock_market.scenarios import build_bars

    bars = build_bars(warmup_rows=100, n_events=1)[:100]
    src = OfflineSource(bars, "", 5)
    s = src.get_session().body
    assert s["event_id"] == f"offline-{bars[-1]['date']}" and s["next_session"] > s["as_of"]
    assert len(src.get_bars(10).body["bars"]) == 10
    p = {"event_id": s["event_id"], "x": 1}
    assert src.post_prediction(p).status == 201 and src.post_prediction(p).status == 200
    assert src.post_prediction({**p, "x": 2}).status == 409
    with pytest.raises(ValueError):
        OfflineSource([], "", 5)


def test_http_source_transport_error_and_token_redaction():
    import httpx

    def boom(request):
        raise httpx.ConnectError("refused for Bearer secret-token")

    src = HttpSource(BASE_URL, "secret-token", transport=httpx.MockTransport(boom))
    reply = src.get_session()
    assert reply.status is None and not reply.ok
    assert reply.error and "secret-token" not in reply.error


def test_http_source_parses_retry_after_and_non_json():
    import httpx

    def handler(request):
        if request.url.path == "/v1/session":
            return httpx.Response(429, json={"error_code": "RL"}, headers={"Retry-After": "7"})
        return httpx.Response(200, content=b"<html>")

    src = HttpSource(BASE_URL, "t", transport=httpx.MockTransport(handler))
    assert src.get_session().retry_after == 7.0
    assert src.get_bars(5).body == {}
    bad = httpx.MockTransport(lambda r: httpx.Response(503, headers={"Retry-After": "soon"}, json=[1]))
    r = HttpSource(BASE_URL, "t", transport=bad).get_session()
    assert r.retry_after is None and r.body == {}
