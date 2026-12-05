import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from fastapi.testclient import TestClient

from nvda.mock_market.market import FINISHED, OPEN, CLOSED, WAITING, MockMarket, Scenario
from nvda.mock_market.scenarios import build_bars
from nvda.mock_market.server import create_app, default_market
from nvda.mock_market.transport import BASE_URL, mock_transport

TOKEN = "t"
H = {"Authorization": f"Bearer {TOKEN}"}


class Clock:
    def __init__(self):
        self.now = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def __call__(self):
        return self.now


def make(scenario=None, clock=None, events=3):
    bars = build_bars(warmup_rows=100, n_events=events)
    m = MockMarket(bars, warmup_rows=100, n_events=events, roll_no="R1", token=TOKEN, session_id="s", scenario=scenario, clock=clock)
    return m, httpx.Client(transport=mock_transport(m), base_url=BASE_URL, headers=H)


def pred(m, **over):
    s = m._session()
    p = {"schema_version": "1.0", "roll_no": "R1", "session_id": "s", "event_id": s["event_id"], "symbol": "NVDA",
         "as_of": s["as_of"], "target_date": s["next_session"], "status": "PREDICTED", "direction": "UP",
         "probability_up": 0.6, "model_version": "v1", "model_sha256": "a" * 64, "trained_through": "2020-01-01",
         "data_sha256": "b" * 64, "drift_detected": False, "reason_code": "OK"}
    p.update(over)
    return p


def ev(m, eid="e1", **over):
    p = {"schema_version": "1.0", "roll_no": "R1", "session_id": "s", "event_id": m._session()["event_id"],
         "evidence_id": eid, "timestamp_utc": "2026-01-01T00:00:00Z", "action": "DRIFT_CHECK", "outcome": "CLEAR",
         "model_version": None, "details": {}}
    p.update(over)
    return p


def test_waiting_session_and_warmup_bars():
    m, c = make()
    s = c.get("/v1/session").json()
    assert s["phase"] == WAITING and s["event_id"] is None and s["as_of"] is None and s["deadline_utc"] is None
    b = c.get("/v1/bars", params={"limit": 50}).json()
    assert b["event_id"] is None and b["as_of"] is None and len(b["bars"]) == 50


def test_open_event_and_bars_agree_and_reveal_one_new_bar_each_time():
    m, c = make()
    m.release_next()
    s = c.get("/v1/session").json()
    b = c.get("/v1/bars", params={"limit": 1500}).json()
    assert s["phase"] == OPEN and b["event_id"] == s["event_id"] and b["as_of"] == s["as_of"] == b["bars"][-1]["date"]
    assert s["next_session"] > s["as_of"] and len(b["bars"]) == 101
    m.release_next()
    assert len(c.get("/v1/bars", params={"limit": 1500}).json()["bars"]) == 102


def test_auth_and_limit_validation():
    m, c = make()
    assert httpx.Client(transport=mock_transport(m), base_url=BASE_URL).get("/v1/session").status_code == 401
    assert c.get("/v1/bars", params={"limit": 0}).status_code == 422
    assert c.get("/v1/bars", params={"limit": "x"}).status_code == 422
    assert c.get("/nope").status_code == 404


def test_prediction_201_then_200_identical_then_409_conflict():
    m, c = make()
    m.release_next()
    p = pred(m)
    first = c.post("/v1/predictions", json=p)
    again = c.post("/v1/predictions", json=p)
    assert first.status_code == 201 and again.status_code == 200 and again.json() == first.json()
    assert c.post("/v1/predictions", json=pred(m, probability_up=0.7)).status_code == 409


def test_closed_event_rejects_new_but_replays_accepted():
    m, c = make()
    m.release_next()
    p = pred(m)
    assert c.post("/v1/predictions", json=p).status_code == 201
    m.close_event()
    assert m.phase == CLOSED
    assert c.post("/v1/predictions", json=p).status_code == 200
    m.release_next()
    stale = c.post("/v1/predictions", json=p)
    assert stale.status_code == 422  # as_of no longer matches the live event


def test_stale_unaccepted_after_close_is_409():
    m, c = make()
    m.release_next()
    p = pred(m)
    m.close_event()
    assert c.post("/v1/predictions", json=p).status_code == 409


def test_deadline_closes_event_by_clock():
    clock = Clock()
    m, c = make(clock=clock)
    m.release_next()
    clock.now += timedelta(seconds=200)
    assert c.get("/v1/session").json()["phase"] == CLOSED


@pytest.mark.parametrize("over,status", [
    ({"probability_up": 1.5}, 422), ({"probability_up": True}, 422), ({"direction": "DOWN"}, 422),
    ({"reason_code": "INVALID_DATA"}, 422), ({"status": "WHATEVER"}, 422), ({"drift_detected": "no"}, 422),
    ({"as_of": "1999-01-01"}, 422), ({"roll_no": "other"}, 403), ({"session_id": "other"}, 409),
    ({"schema_version": "2"}, 422),
])
def test_prediction_validation(over, status):
    m, c = make()
    m.release_next()
    assert c.post("/v1/predictions", json=pred(m, **over)).status_code == status


def test_abstention_rules():
    m, c = make()
    m.release_next()
    ok = pred(m, status="ABSTAINED", direction=None, probability_up=None, reason_code="INVALID_DATA")
    assert c.post("/v1/predictions", json=ok).status_code == 201
    m2, c2 = make()
    m2.release_next()
    assert c2.post("/v1/predictions", json=pred(m2, status="ABSTAINED", reason_code="OK")).status_code == 422


def test_missing_keys_bad_json_and_oversize():
    m, c = make()
    m.release_next()
    assert c.post("/v1/predictions", json={"a": 1}).status_code == 422
    assert c.post("/v1/predictions", content=b"{nope").status_code == 422
    assert c.post("/v1/predictions", content=b"[]").status_code == 422
    assert c.post("/v1/agent-events", content=b"x" * 70000).status_code == 413


def test_evidence_semantics():
    m, c = make()
    m.release_next()
    e = ev(m)
    assert c.post("/v1/agent-events", json=e).status_code == 201
    assert c.post("/v1/agent-events", json=e).status_code == 200
    assert c.post("/v1/agent-events", json={**e, "outcome": "OTHER"}).status_code == 409
    assert c.post("/v1/agent-events", json=ev(m, "e2", event_id=None)).status_code == 201
    for bad in ({"evidence_id": ""}, {"evidence_id": "x" * 129}, {"action": "NOPE"}, {"outcome": ""},
                {"details": []}, {"model_version": 3}, {"timestamp_utc": "yesterday"}):
        assert c.post("/v1/agent-events", json=ev(m, "e3", **bad)).status_code == 422
    assert c.post("/v1/agent-events", json=ev(m, "e4", event_id="evt-9999")).status_code == 409


def test_scripted_faults_consumed_in_order_with_retry_after():
    m, c = make(Scenario(faults={"/v1/predictions": [(503, None), (429, 2)]}))
    m.release_next()
    p = pred(m)
    r1 = c.post("/v1/predictions", json=p)
    r2 = c.post("/v1/predictions", json=p)
    r3 = c.post("/v1/predictions", json=p)
    assert (r1.status_code, r2.status_code, r3.status_code) == (503, 429, 201)
    assert r2.headers["retry-after"] == "2" and "retry-after" not in r1.headers


@pytest.mark.parametrize("kind", ["null_close", "duplicate_date", "negative_volume", "bad_ohlc"])
def test_malformed_scenarios_only_hit_their_event(kind):
    from nvda.data.validate import validate_records

    m, c = make(Scenario(malformed={0: [kind]}))
    m.release_next()
    assert not validate_records(c.get("/v1/bars", params={"limit": 1500}).json()["bars"]).ok
    m.release_next()
    assert validate_records(c.get("/v1/bars", params={"limit": 1500}).json()["bars"]).ok


def test_unknown_corruption_raises():
    m, c = make(Scenario(malformed={0: ["nope"]}))
    m.release_next()
    with pytest.raises(ValueError):
        m.snapshot(10)


def test_correction_repairs_an_earlier_bar_permanently():
    m0, _ = make()
    m0.release_next()
    target_date = m0.snapshot(1500)[-3]["date"]
    m, c = make(Scenario(corrections={1: {}}))
    m.scenario.corrections[1] = {target_date: {"close": 0.5, "low": 0.4, "high": 0.9, "open": 0.5}}
    m.release_next()
    before = {b["date"]: b for b in c.get("/v1/bars", params={"limit": 1500}).json()["bars"]}[target_date]
    m.release_next()
    after = {b["date"]: b for b in c.get("/v1/bars", params={"limit": 1500}).json()["bars"]}[target_date]
    assert before["close"] != 0.5 and after["close"] == 0.5


def test_finish_reveals_final_bar_and_evidence_deadline():
    m, c = make()
    for _ in range(3):
        m.release_next()
    m.release_next()  # past the last event -> FINISHED
    s = c.get("/v1/session").json()
    b = c.get("/v1/bars", params={"limit": 1500}).json()
    assert s["phase"] == FINISHED and s["event_id"] is None and s["next_session"] is None and s["evidence_deadline_utc"]
    assert len(b["bars"]) == 104 and b["bars"][-1]["date"] == s["as_of"]
    m.release_next()  # no-op once finished
    assert m.phase == FINISHED


def test_constructor_requires_enough_bars():
    with pytest.raises(ValueError):
        MockMarket(build_bars(warmup_rows=10, n_events=1), warmup_rows=10, n_events=5)


def test_http_server_wrapper_and_control():
    m = default_market(n_events=2, window=60, shift_after=1, roll_no="R1", token=TOKEN, session_id="s")
    client = TestClient(create_app(m))
    assert client.get("/v1/session").status_code == 401
    assert client.post("/_control/release").json() == {"phase": OPEN}
    s = client.get("/v1/session", headers=H).json()
    assert s["phase"] == OPEN
    assert client.post("/_control/close").json() == {"phase": CLOSED}
    assert client.post("/_control/finish").json() == {"phase": FINISHED}
    json.dumps(client.get("/v1/bars?limit=5", headers=H).json())


def test_shift_changes_volatility():
    import numpy as np

    bars = build_bars(warmup_rows=100, n_events=60, shift_after=30)
    closes = np.array([b["close"] for b in bars])
    r = np.diff(np.log(closes))
    assert r[100 + 30:].std() > 1.5 * r[100:100 + 29].std()
