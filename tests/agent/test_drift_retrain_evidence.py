from nvda.agent.evidence import EvidenceWorker, make_evidence_id
from nvda.agent.ports import DriftResult, RetrainOutcome
from nvda.agent.policy import Choice, drift_is_extreme, next_choice
from nvda.mock_market.market import Scenario

from .conftest import counter, make_market, make_stack, run_events


class Drift:
    def __init__(self, *results):
        self.results = list(results)
        self.calls = 0

    def check(self, bars, matured):
        self.calls += 1
        return self.results[min(self.calls - 1, len(self.results) - 1)]


def detected(stat=0.3, thr=0.2):
    return DriftResult(True, stat, thr, "last-60-vs-ref", "feature", {"feature": "vol_20"})


CLEAR = DriftResult(False, 0.05, 0.2, "last-60-vs-ref", "feature", {})


class Retrainer:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.requests = []

    def request(self, *, trigger_evidence_id, bars):
        self.requests.append((trigger_evidence_id, len(bars)))
        out = self.outcomes[min(len(self.requests) - 1, len(self.outcomes) - 1)]
        if isinstance(out, Exception):
            raise out
        return out


def actions(stack):
    return [(e["action"], e["outcome"]) for e in stack.logs.agent_events.read()]


def test_drift_check_every_event_goes_to_evidence_outbox_with_unique_ids(tmp_path, trained_registry):
    market = make_market(events=3)
    stack = make_stack(tmp_path, market, trained_registry, drift=Drift(CLEAR))
    run_events(stack, 3)
    rows = stack.store.pending_evidence("mock-session", limit=100)
    drift_rows = [r for r in rows if r["payload"]["action"] == "DRIFT_CHECK"]
    assert len(drift_rows) == 3
    ids = [r["evidence_id"] for r in rows]
    assert len(ids) == len(set(ids)) and all(0 < len(i) <= 128 for i in ids)
    d = drift_rows[0]["payload"]
    assert d["outcome"] == "CLEAR" and d["details"]["threshold"] == 0.2 and d["details"]["statistic"] == 0.05
    assert set(d) == {"schema_version", "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc", "action",
                      "outcome", "model_version", "details"}


def test_worker_delivers_and_logs_receipts_then_retries_transients(tmp_path, trained_registry):
    market = make_market(events=2, scenario=Scenario(faults={"/v1/agent-events": [(503, None)]}))
    stack = make_stack(tmp_path, market, trained_registry)
    run_events(stack, 2)
    worker = EvidenceWorker(stack.source, stack.store, stack.logs)
    assert worker.drain_once() == 0  # first call hits the scripted 503 and stops, items stay pending
    assert stack.store.count_evidence("mock-session", "PENDING") > 0
    delivered = worker.drain_once()
    assert delivered > 0 and stack.store.count_evidence("mock-session", "PENDING") == 0
    receipts = stack.logs.receipts.read()
    assert receipts[0]["http_status"] == 503 and receipts[0]["error"] and receipts[0]["receipt"] is None
    assert all({"timestamp_utc", "payload", "http_status", "receipt", "error"} <= set(r) for r in receipts)
    assert len(market.evidence) == delivered
    assert worker.drain_once() == 0  # nothing resent once accepted


def test_worker_marks_rejected_and_expired(tmp_path, trained_registry):
    market = make_market(events=1)
    stack = make_stack(tmp_path, market, trained_registry)
    run_events(stack, 1)
    stack.store.insert_evidence("mock-session", "bad", None, {"schema_version": "1.0"})
    EvidenceWorker(stack.source, stack.store, stack.logs).drain_once()
    assert stack.store.count_evidence("mock-session", "REJECTED") == 1
    stack.store.insert_evidence("mock-session", "late", None, {"schema_version": "1.0"})
    EvidenceWorker(stack.source, stack.store, stack.logs, cutoff=lambda: "2000-01-01T00:00:00Z").drain_once()
    assert stack.store.count_evidence("mock-session", "EXPIRED") == 1


def test_evidence_path_never_blocks_or_touches_prediction(tmp_path, trained_registry):
    market = make_market(events=1)
    stack = make_stack(tmp_path, market, trained_registry)
    stack.market.scenario.faults["/v1/agent-events"] = [(503, None)] * 100
    run_events(stack, 1)
    assert ("POST", "/v1/agent-events") not in market.requests  # agent itself never uploads evidence
    assert "evt-0001" in market.predictions


def test_offline_mode_sends_no_central_evidence(tmp_path, trained_registry):
    market = make_market(events=1)
    stack = make_stack(tmp_path, market, trained_registry, central=False)
    run_events(stack, 1)
    assert stack.store.pending_evidence("mock-session") == []
    assert stack.logs.agent_events.read()  # still logged locally


def test_validation_failure_is_sent_as_evidence(tmp_path, trained_registry):
    market = make_market(events=1, scenario=Scenario(malformed={0: ["null_close"]}))
    stack = make_stack(tmp_path, market, trained_registry)
    run_events(stack, 1)
    kinds = [(r["payload"]["action"], r["payload"]["outcome"]) for r in stack.store.pending_evidence("mock-session", 100)]
    assert ("VALIDATE", "FAILED") in kinds and ("ABSTAIN", "INVALID_DATA") in kinds


def test_make_evidence_id_truncates_long_ids():
    long = make_evidence_id("e" * 300, "DRIFT_CHECK", 7)
    assert len(long) <= 128 and make_evidence_id("evt-1", "PROMOTE", 3) == "evt-1-promote-3"
    assert make_evidence_id(None, "ERROR", 1) == "session-error-1"


# ------------------------------------------------------------------ drift policy


def test_new_drift_alert_triggers_retrain_once_and_prediction_still_served(tmp_path, trained_registry):
    retr = Retrainer(RetrainOutcome("rejected", ("NOT_BETTER",), None))
    market = make_market(events=3)
    stack = make_stack(tmp_path, market, trained_registry, drift=Drift(detected()), retrainer=retr)
    run_events(stack, 3)
    assert len(retr.requests) == 1  # same ongoing alert does not retrain again
    first = market.predictions["evt-0001"]["payload"]
    assert first["status"] == "PREDICTED" and first["drift_detected"] is True
    assert counter(stack.metrics, "nvda_drift_detected") == 1
    assert counter(stack.metrics, "nvda_model_retrains_total", outcome="rejected") == 1
    acts = [a for a, _ in actions(stack)]
    for a in ("RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK", "REJECT"):
        assert a in acts
    trigger = retr.requests[0][0]
    assert trigger.startswith("evt-0001-drift_check")
    sent = {r["payload"]["action"] for r in stack.store.pending_evidence("mock-session", 200)}
    assert {"DRIFT_CHECK", "RETRAIN_REQUESTED", "QUALITY_CHECK", "REJECT"} <= sent


def test_promoted_candidate_becomes_serving_model(tmp_path, trained_registry):
    market = make_market(events=2)
    holder = {}

    class Promoting:
        def request(self, *, trigger_evidence_id, bars):
            reg = holder["stack"].serving.registry
            from nvda.agent.serving import SERVING_CANDIDATE
            from nvda.features import FEATURE_COLUMNS, make_dataset
            from nvda.model.candidates import candidates

            ds = make_dataset(list(bars))
            model = candidates()[SERVING_CANDIDATE][1]().fit(ds.X, ds.y)
            version = reg.next_version()
            reg.add_version(version, model, trained_through=str(ds.label_dates.max()), data_sha256=None,
                            feature_columns=list(FEATURE_COLUMNS))
            reg.promote(version, {"decision": {}})
            return RetrainOutcome("promoted", (), version)

    stack = make_stack(tmp_path, market, trained_registry, drift=Drift(detected(), CLEAR), retrainer=Promoting())
    holder["stack"] = stack
    run_events(stack, 2)
    # retraining ran synchronously here, so the hot-swapped model already serves the triggering event
    for key in ("evt-0001", "evt-0002"):
        pay = market.predictions[key]["payload"]
        assert pay["model_version"] == "nvda-v2" and pay["trained_through"] <= pay["as_of"]
    assert stack.serving.registry.current()["version"] == "nvda-v2"
    assert counter(stack.metrics, "nvda_model_retrains_total", outcome="promoted") == 1
    promote = [e for e in stack.logs.agent_events.read() if e["action"] == "PROMOTE"][0]["details"]
    assert promote["old_version"] == "nvda-v1" and promote["new_version"] == "nvda-v2" and promote["now_serving"] is True
    assert counter(stack.metrics, "nvda_drift_detected") == 0  # cleared on event 2


def test_blocked_retrain_resumes_automatically_on_later_event(tmp_path, trained_registry):
    retr = Retrainer(RetrainOutcome("blocked", ("INSUFFICIENT_LABELS",), None), RetrainOutcome("rejected", ("X",), None))
    market = make_market(events=3)
    stack = make_stack(tmp_path, market, trained_registry, drift=Drift(detected(), CLEAR), retrainer=retr)
    run_events(stack, 3)
    assert len(retr.requests) == 2 and retr.requests[0][0] == retr.requests[1][0]  # resumed with the original trigger
    assert ("RETRAIN_REQUESTED", "BLOCKED") in actions(stack)
    assert stack.store.get_kv("retrain_pending") is None
    assert counter(stack.metrics, "nvda_model_retrains_total", outcome="rejected") == 1


def test_failed_retrain_counts_and_logs_error(tmp_path, trained_registry):
    retr = Retrainer(RuntimeError("disk full"))
    market = make_market(events=1)
    stack = make_stack(tmp_path, market, trained_registry, drift=Drift(detected()), retrainer=retr)
    run_events(stack, 1)
    assert counter(stack.metrics, "nvda_model_retrains_total", outcome="failed") == 1
    assert ("ERROR", "RETRAIN_FAILED") in actions(stack) and "evt-0001" in market.predictions


def test_default_noretrainer_records_blocked(tmp_path, trained_registry):
    market = make_market(events=1)
    stack = make_stack(tmp_path, market, trained_registry, drift=Drift(detected()))
    run_events(stack, 1)
    assert ("RETRAIN_REQUESTED", "BLOCKED") in actions(stack)


def test_extreme_drift_abstains_drift_unsafe(tmp_path, trained_registry):
    market = make_market(events=1)
    stack = make_stack(tmp_path, market, trained_registry, drift=Drift(detected(stat=1.0, thr=0.2)))
    run_events(stack, 1)
    p = market.predictions["evt-0001"]["payload"]
    assert (p["status"], p["reason_code"], p["drift_detected"]) == ("ABSTAINED", "DRIFT_UNSAFE", True)
    assert p["model_version"] == "nvda-v1"


def test_drift_checker_exception_is_not_fatal(tmp_path, trained_registry):
    class Broken:
        def check(self, bars, matured):
            raise RuntimeError("bad")

    market = make_market(events=1)
    stack = make_stack(tmp_path, market, trained_registry, drift=Broken())
    run_events(stack, 1)
    assert market.predictions["evt-0001"]["payload"]["status"] == "PREDICTED"
    assert ("ERROR", "DRIFT_CHECKER_FAILED") in actions(stack)


def test_policy_choices_are_pure_and_ordered():
    class Ctx:
        fetched = validated = drift_checked = retrain_wanted = retrain_requested = submitted = recorded = model_failed = False
        envelope = None
        drift = None

        class assessment:
            verdict = "OK"
            reasons = ()

    c = Ctx()
    assert next_choice(c).tool == "FETCH"
    c.fetched = True
    assert next_choice(c).tool == "VALIDATE"
    c.validated = True
    assert next_choice(c).tool == "DRIFT_CHECK"
    c.drift_checked = True
    c.retrain_wanted = True
    assert next_choice(c).tool == "RETRAIN_REQUESTED"
    c.retrain_requested = True
    assert next_choice(c) == Choice("PREDICT", "data safe; model forecast")
    c.model_failed = True
    assert next_choice(c).abstain_code == "MODEL_UNAVAILABLE"
    assert not drift_is_extreme(None) and not drift_is_extreme(DriftResult(True, None, None, "w", "feature"))
    assert drift_is_extreme(DriftResult(True, 0.7, 0.2, "w", "feature"))
    assert not drift_is_extreme(DriftResult(True, 0.5, 0.2, "w", "feature"))
