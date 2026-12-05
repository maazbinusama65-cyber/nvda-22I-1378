"""The agent: an explicit state machine whose policy chooses among tools, logging every call.

IDLE -> FETCH -> VALIDATE -> DRIFT_CHECK -> (RETRAIN_REQUESTED) -> PREDICT | ABSTAIN -> SUBMIT -> RECORD -> IDLE
"""
from __future__ import annotations

import json
import math
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from nvda.agent import policy
from nvda.agent.assess import Assessment, assess
from nvda.agent.evidence import EvidenceQueue
from nvda.agent.logs import EvidenceLogs, utc_now
from nvda.agent.ports import DriftChecker, DriftResult, MaturedPrediction, NoDriftChecker, NoRetrainer, Retrainer, RetrainOutcome
from nvda.agent.serving import ServingModel, ServingProvider
from nvda.agent.source import MarketSource
from nvda.agent.store import ACCEPTED, PENDING, Store
from nvda.agent.submitter import Submitter, parse_utc
from nvda.config import Config
from nvda.data.snapshot import merge_history, safe_canonical_sha256
from nvda.data.validate import ValidationResult, validate_records
from nvda.features import build_features
from nvda.metrics import Metrics
from nvda.notify import Notifier, NullNotifier

MAX_REFETCH = 3
MAX_ISSUES_LOGGED = 20


@dataclass
class AgentStatus:
    last_event_id: str | None = None
    state: str = "IDLE"
    last_action: str | None = None
    model_version: str | None = None
    drift_detected: bool | None = None
    last_receipt_id: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def update(self, **fields: Any) -> None:
        with self.lock:
            for key, value in fields.items():
                setattr(self, key, value)

    def snapshot(self, roll_no: str) -> dict[str, Any]:
        with self.lock:
            return {"roll_no": roll_no, "last_event_id": self.last_event_id, "state": self.state,
                    "last_action": self.last_action, "model_version": self.model_version,
                    "drift_detected": self.drift_detected, "last_receipt_id": self.last_receipt_id}


@dataclass
class EventContext:
    session: dict[str, Any]
    event_id: str
    as_of: str
    started: float = field(default_factory=time.monotonic)
    fetched: bool = False
    validated: bool = False
    drift_checked: bool = False
    retrain_wanted: bool = False
    retrain_requested: bool = False
    submitted: bool = False
    recorded: bool = False
    model_failed: bool = False
    raw_bars: list[dict[str, Any]] = field(default_factory=list)
    data_sha: str | None = None
    validation: ValidationResult | None = None
    merged: tuple[dict[str, Any], ...] = ()
    assessment: Assessment | None = None
    matured: list[MaturedPrediction] = field(default_factory=list)
    drift: DriftResult | None = None
    drift_evidence_id: str | None = None
    serving: ServingModel | None = None
    envelope: dict[str, Any] | None = None
    submit_status: str | None = None
    aborted: bool = False


@dataclass(frozen=True)
class PollResult:
    sleep: float
    finished: bool = False


class Agent:
    def __init__(self, cfg: Config, source: MarketSource, store: Store, logs: EvidenceLogs, serving: ServingProvider,
                 metrics: Metrics, *, drift_checker: DriftChecker | None = None, retrainer: Retrainer | None = None,
                 central_evidence: bool | None = None, sleep: Callable[[float], None] = time.sleep,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc), async_retrain: bool = True,
                 notifier: Notifier | None = None) -> None:
        self.cfg, self.source, self.store, self.logs, self.serving, self.metrics = cfg, source, store, logs, serving, metrics
        self.drift_checker = drift_checker or NoDriftChecker()
        self.retrainer = retrainer or NoRetrainer()
        self.queue = EvidenceQueue(store, logs, central=cfg.is_replay if central_evidence is None else central_evidence)
        self.notifier = notifier or NullNotifier()
        self.submitter = Submitter(source, store, logs, metrics, sleep=sleep, now=now, notifier=self.notifier)
        self._now = now
        self.status = AgentStatus()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="retrain") if async_retrain else None
        self._retrain_future: Future | None = None
        self._lock = threading.RLock()
        self._tools: dict[str, Callable[[EventContext, policy.Choice], None]] = {
            policy.FETCH: self._tool_fetch, policy.VALIDATE: self._tool_validate, policy.DRIFT_CHECK: self._tool_drift,
            policy.RETRAIN: self._tool_retrain, policy.PREDICT: self._tool_predict, policy.ABSTAIN: self._tool_abstain,
            policy.SUBMIT: self._tool_submit, policy.RECORD: self._tool_record}
        self._restore_status()

    # ---------------------------------------------------------------- plumbing

    @property
    def session_id(self) -> str:
        return self.cfg.session_id or "offline"

    @property
    def evidence_cutoff(self) -> str | None:
        return self.store.get_kv("evidence_deadline_utc")

    def _restore_status(self) -> None:
        last = self.store.latest_decision(self.session_id)
        if last:
            receipt = last["receipt"] or {}
            self.status.update(last_event_id=last["event_id"], last_receipt_id=receipt.get("receipt_id"),
                               model_version=last["payload"].get("model_version"))
        self.status.update(drift_detected=self.store.get_kv("drift_prev") == "1" if self.store.get_kv("drift_prev") else None)

    def latest_prediction(self) -> dict[str, Any] | None:
        last = self.store.latest_decision(self.session_id)
        return last["payload"] if last else None

    def _log(self, action: str, outcome: str, ctx: EventContext | None, *, details: dict[str, Any] | None = None,
             event_id: str | None = None, force_central: bool = False) -> str | None:
        model = self.serving.loaded.version if self.serving.loaded else None
        eid = event_id if event_id is not None else (ctx.event_id if ctx else None)
        self.status.update(last_action=action, model_version=model)
        return self.queue.record(action, outcome, event_id=eid, model_version=model, details=details, force_central=force_central)

    # -------------------------------------------------------------------- poll

    def poll_once(self) -> PollResult:
        """One poll cycle. Never raises for ordinary failures; crashes (BaseException) propagate by design."""
        try:
            return self._poll()
        except Exception as exc:  # noqa: BLE001 - the loop must survive anything but process death
            self._log("ERROR", "POLL_FAILED", None, details={"error": f"{type(exc).__name__}: {exc}"}, force_central=True)
            self.status.update(state="IDLE")
            return PollResult(self.cfg.poll_seconds)

    def _poll(self) -> PollResult:
        reply = self.source.get_session()
        if not reply.ok:
            self._log("ERROR", "SESSION_UNAVAILABLE", None, details={"http_status": reply.status, "error": reply.error})
            return PollResult(self.cfg.poll_seconds)
        session = reply.body
        sleep = float(session.get("poll_seconds") or self.cfg.poll_seconds)
        if session.get("evidence_deadline_utc"):
            self.store.set_kv("evidence_deadline_utc", session["evidence_deadline_utc"])
        phase = session.get("phase")
        self._recover_pending(session)
        if phase == "WAITING":
            self._warmup(session)
        elif phase == "OPEN":
            event_id = session.get("event_id")
            if event_id and self.store.get_decision(self.session_id, event_id) is None:
                self.process_event(session)
        elif phase == "FINISHED":
            self._finish(session)
            return PollResult(sleep, finished=True)
        self.status.update(state="IDLE")
        return PollResult(sleep)

    def _recover_pending(self, session: dict[str, Any]) -> None:
        """Re-send persisted envelopes unchanged (restart, or timeouts). Never creates a new decision."""
        for row in self.store.pending_decisions(self.session_id):
            live = session.get("phase") == "OPEN" and row["event_id"] == session.get("event_id")
            deadline = parse_utc(session.get("deadline_utc")) if live else self._now()
            self.submitter.submit(self.session_id, row["event_id"], deadline)
            self._sync_receipt(row["event_id"])

    def _sync_receipt(self, event_id: str) -> None:
        row = self.store.get_decision(self.session_id, event_id)
        if row and row["status"] == ACCEPTED and row["receipt"]:
            self.status.update(last_receipt_id=row["receipt"].get("receipt_id"))

    # ----------------------------------------------------- warm-up and finish

    def _ingest_background(self, label: str) -> ValidationResult | None:
        reply = self.source.get_bars(self.cfg.bars_limit)
        if not reply.ok:
            self._log("ERROR", f"{label}_FETCH_FAILED", None, details={"http_status": reply.status, "error": reply.error})
            return None
        validation = validate_records(reply.body.get("bars", []))
        merged = merge_history(self.store.load_history(), validation)
        self.store.replace_history(list(merged))
        self._log("FETCH", label, None, details={"rows": validation.total_rows, "clean_rows": len(validation.clean)})
        return validation

    def _warmup(self, session: dict[str, Any]) -> None:
        if self.store.get_kv(f"warmup:{self.session_id}"):
            return
        if self._ingest_background("WARMUP") is not None:
            self.store.set_kv(f"warmup:{self.session_id}", "1")
        self.serving.reload()

    def _finish(self, session: dict[str, Any]) -> None:
        if self.store.get_kv(f"finished:{self.session_id}"):
            return
        if self._ingest_background("FINISHED") is not None:
            self.store.set_kv(f"finished:{self.session_id}", "1")
            self.status.update(state="FINISHED")

    # ------------------------------------------------------------ event driver

    def process_event(self, session: dict[str, Any]) -> EventContext:
        ctx = EventContext(session=session, event_id=session["event_id"], as_of=session["as_of"])
        for _ in range(16):  # the state machine is acyclic; the bound is a safety net
            choice = policy.next_choice(ctx)
            if choice.tool == policy.DONE or ctx.aborted:
                break
            self.status.update(state=choice.tool)
            self._tools[choice.tool](ctx, choice)
        self.status.update(state="IDLE")
        return ctx

    # ------------------------------------------------------------------- tools

    def _tool_fetch(self, ctx: EventContext, _: policy.Choice) -> None:
        for attempt in range(1, MAX_REFETCH + 1):
            reply = self.source.get_bars(self.cfg.bars_limit)
            body = reply.body if reply.ok else {}
            same = (body.get("session_id"), body.get("event_id"), body.get("as_of")) == (
                ctx.session.get("session_id"), ctx.event_id, ctx.as_of)
            if reply.ok and same and isinstance(body.get("bars"), list):
                ctx.raw_bars = body["bars"]
                ctx.fetched = True
                self._archive(ctx, body)
                self._log("FETCH", "OK", ctx, details={"rows": len(ctx.raw_bars), "attempt": attempt, "data_sha256": ctx.data_sha})
                return
            self._log("FETCH", "MISMATCH" if reply.ok else "FAILED", ctx, details={
                "attempt": attempt, "http_status": reply.status, "error": reply.error,
                "got": [body.get("session_id"), body.get("event_id"), body.get("as_of")], "want": [ctx.event_id, ctx.as_of]})
            fresh = self.source.get_session()  # event may have changed between the two requests: re-poll
            if not fresh.ok or fresh.body.get("event_id") != ctx.event_id:
                break
        ctx.aborted = True  # nothing was decided; the next poll starts over

    def _archive(self, ctx: EventContext, body: dict[str, Any]) -> None:
        ctx.data_sha = safe_canonical_sha256(ctx.raw_bars)
        folder = self.logs.root / "snapshots" / self.session_id
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{ctx.event_id}-{(ctx.data_sha or 'unhashable')[:12]}.json"
        if not target.exists():
            temp = target.with_suffix(".tmp")
            temp.write_text(json.dumps(body, sort_keys=True, ensure_ascii=False, default=str), encoding="utf-8")
            temp.replace(target)

    def _tool_validate(self, ctx: EventContext, _: policy.Choice) -> None:
        validation = validate_records(ctx.raw_bars)
        ctx.validation = validation
        ctx.merged = merge_history(self.store.load_history(), validation)
        self.store.replace_history(list(ctx.merged))
        ctx.assessment = assess(validation, ctx.merged, ctx.as_of)
        ctx.matured = self._settle(ctx.merged)
        ctx.validated = True
        if validation.errors:
            self.metrics.validation_failures_total.inc()
        details = {"rows": validation.total_rows, "clean_rows": len(validation.clean), "verdict": ctx.assessment.verdict,
                   "reasons": list(ctx.assessment.reasons),
                   "issues": [{"code": i.code, "date": i.date, "severity": i.severity} for i in validation.issues[:MAX_ISSUES_LOGGED]]}
        self._log("VALIDATE", "FAILED" if validation.errors else "OK", ctx, details=details, force_central=bool(validation.errors))

    def _settle(self, merged: Sequence[dict[str, Any]]) -> list[MaturedPrediction]:
        """Outcomes are inferred only when the target bar has actually been released and is valid."""
        close = {b["date"]: b["close"] for b in merged}
        out = []
        for row in self.store.predictions(self.session_id):
            if row["as_of"] in close and row["target_date"] in close:
                out.append(MaturedPrediction(row["as_of"], row["target_date"], row["probability_up"],
                                             int(close[row["target_date"]] > close[row["as_of"]])))
        return out

    def _tool_drift(self, ctx: EventContext, _: policy.Choice) -> None:
        try:
            drift = self.drift_checker.check(ctx.merged, ctx.matured)
        except Exception as exc:  # noqa: BLE001
            drift = DriftResult(False, None, None, "error", "none", {"error": f"{type(exc).__name__}: {exc}"})
            self._log("ERROR", "DRIFT_CHECKER_FAILED", ctx, details=drift.details, force_central=True)
        ctx.drift = drift
        ctx.drift_checked = True
        self.metrics.drift_detected.set(1 if drift.detected else 0)
        self.status.update(drift_detected=drift.detected)
        details = {"statistic": drift.statistic, "threshold": drift.threshold, "window": drift.window, "kind": drift.kind,
                   "matured_labels": len(ctx.matured), "result": "DETECTED" if drift.detected else "CLEAR", **drift.details}
        ctx.drift_evidence_id = self._log("DRIFT_CHECK", "DETECTED" if drift.detected else "CLEAR", ctx, details=details)
        previous = self.store.get_kv("drift_prev") == "1"
        self.store.set_kv("drift_prev", "1" if drift.detected else "0")
        pending = self.store.get_kv("retrain_pending")
        ctx.retrain_wanted = (drift.detected and not previous) or pending is not None
        if drift.detected and not previous:
            self.notifier.notify("drift", f"drift detected ({drift.kind}) at event {ctx.event_id}; a retrain was requested")

    def _tool_retrain(self, ctx: EventContext, _: policy.Choice) -> None:
        ctx.retrain_requested = True
        pending = self.store.get_kv("retrain_pending")
        trigger = pending or ctx.drift_evidence_id or f"{ctx.event_id}-drift"
        if self._retrain_future is not None and not self._retrain_future.done():
            return  # one retrain at a time; the running one will settle the alert
        self._log("RETRAIN_REQUESTED", "REQUESTED", ctx, details={
            "trigger_evidence_id": trigger, "data_sha256": ctx.data_sha, "label_cutoff": ctx.as_of,
            "resumed_after_block": pending is not None})
        bars = tuple(ctx.merged)
        if self._executor is None:
            self._run_retrain(trigger, bars, ctx.event_id, ctx.data_sha)
        else:
            self._retrain_future = self._executor.submit(self._run_retrain, trigger, bars, ctx.event_id, ctx.data_sha)

    def wait_retrain(self, timeout: float | None = None) -> None:
        if self._retrain_future is not None:
            self._retrain_future.result(timeout)

    def _run_retrain(self, trigger: str, bars: tuple[dict[str, Any], ...], event_id: str, data_sha: str | None) -> None:
        old = self.serving.loaded
        base = {"trigger_evidence_id": trigger, "data_sha256": data_sha, "label_cutoff": bars[-1]["date"] if bars else None}
        try:
            result: RetrainOutcome = self.retrainer.request(trigger_evidence_id=trigger, bars=bars)
        except Exception as exc:  # noqa: BLE001
            result = RetrainOutcome("failed", (f"{type(exc).__name__}: {exc}",), None)
        reasons = list(result.reasons)
        if result.outcome == "blocked":
            self.store.set_kv("retrain_pending", trigger)  # auto-resumes on the next processed event
            self._log("RETRAIN_REQUESTED", "BLOCKED", None, event_id=event_id, details={**base, "reasons": reasons})
            return
        self.store.delete_kv("retrain_pending")
        self.notifier.notify("retrain", f"retrain {result.outcome}" + (f" ({result.version})" if result.version else ""))
        self.metrics.retrains_total.labels(outcome=result.outcome if result.outcome in ("promoted", "rejected") else "failed").inc()
        if result.outcome == "failed":
            self._log("TRAIN", "FAILED", None, event_id=event_id, details={**base, "reasons": reasons})
            self._log("ERROR", "RETRAIN_FAILED", None, event_id=event_id, details={**base, "reasons": reasons}, force_central=True)
            return
        self._log("TRAIN", "COMPLETED", None, event_id=event_id, details={**base, "candidate_version": result.version})
        passed = result.outcome == "promoted"
        self._log("QUALITY_CHECK", "PASS" if passed else "FAIL", None, event_id=event_id,
                  details={**base, "reasons": reasons, "incumbent_version": old.version if old else None})
        if not passed:
            self._log("REJECT", "INCUMBENT_KEPT", None, event_id=event_id, details={
                **base, "reasons": reasons, "serving_version": old.version if old else None})
            return
        new = self.serving.reload()
        self._log("PROMOTE", "SERVING", None, event_id=event_id, details={
            **base, "old_version": old.version if old else None, "old_sha256": old.manifest["model_sha256"] if old else None,
            "new_version": new.version if new else result.version, "new_sha256": new.manifest["model_sha256"] if new else None,
            "now_serving": bool(new and new.version == result.version)}, force_central=True)

    def _model_fields(self, ctx: EventContext) -> dict[str, Any]:
        m = ctx.serving
        return {"model_version": m.version if m else None, "model_sha256": m.manifest["model_sha256"] if m else None,
                "trained_through": m.manifest["trained_through"] if m else None}

    def _envelope(self, ctx: EventContext, *, status: str, probability: float | None, reason: str) -> dict[str, Any]:
        direction = None if probability is None else ("UP" if probability > 0.5 else "DOWN")
        return {"schema_version": "1.0", "roll_no": self.cfg.roll_no, "session_id": self.session_id, "event_id": ctx.event_id,
                "symbol": ctx.session.get("symbol") or "NVDA", "as_of": ctx.as_of, "target_date": ctx.session.get("next_session"),
                "status": status, "direction": direction, "probability_up": probability, **self._model_fields(ctx),
                "data_sha256": ctx.data_sha, "drift_detected": bool(ctx.drift.detected) if ctx.drift else False,
                "reason_code": reason}

    def _tool_predict(self, ctx: EventContext, choice: policy.Choice) -> None:
        try:
            ctx.serving, note = self.serving.for_event(ctx.as_of, list(ctx.merged))
            if note:
                self._log("ERROR", "MODEL_GUARD_FALLBACK", ctx, details={"note": note, "using": ctx.serving.version if ctx.serving else None})
            if ctx.serving is None:
                raise RuntimeError("no model could be loaded or fitted")
            cols = ctx.serving.manifest["feature_columns"]
            row = build_features(ctx.merged)[cols].iloc[[-1]]
            probability = float(ctx.serving.model.predict_up(row)[0])
            if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                raise ValueError(f"model returned an unusable probability: {probability}")
        except Exception as exc:  # noqa: BLE001
            ctx.model_failed = True
            self._log("ERROR", "PREDICT_FAILED", ctx, details={"error": f"{type(exc).__name__}: {exc}"})
            return
        ctx.envelope = self._envelope(ctx, status="PREDICTED", probability=probability, reason="OK")
        self._log("PREDICT", "OK", ctx, details={"probability_up": probability, "direction": ctx.envelope["direction"],
                                                 "model_source": ctx.serving.source, "choice": choice.reason})

    def _tool_abstain(self, ctx: EventContext, choice: policy.Choice) -> None:
        code = choice.abstain_code or "MODEL_UNAVAILABLE"
        if ctx.serving is None and self.serving.loaded is not None and code != "MODEL_UNAVAILABLE":
            ctx.serving = self.serving.loaded
        ctx.envelope = self._envelope(ctx, status="ABSTAINED", probability=None, reason=code)
        self._log("ABSTAIN", code, ctx, details={"reason_code": code, "why": choice.reason,
                                                 "assessment": list(ctx.assessment.reasons) if ctx.assessment else []})

    def _tool_submit(self, ctx: EventContext, _: policy.Choice) -> None:
        env = ctx.envelope
        assert env is not None
        created = self.store.insert_decision(self.session_id, ctx.event_id, env, utc_now())  # persist BEFORE sending
        if created and env["status"] == "PREDICTED":
            self.store.record_prediction(self.session_id, env["as_of"], env["target_date"], env["probability_up"])
        deadline = parse_utc(ctx.session.get("deadline_utc"))
        ctx.submit_status = self.submitter.submit(self.session_id, ctx.event_id, deadline)
        ctx.submitted = True
        self._log("SUBMIT", ctx.submit_status, ctx, details={"status": env["status"], "attempts": self.store.get_decision(
            self.session_id, ctx.event_id)["attempts"]})

    def _tool_record(self, ctx: EventContext, _: policy.Choice) -> None:
        ctx.recorded = True
        self._sync_receipt(ctx.event_id)
        self.status.update(last_event_id=ctx.event_id)
        self.metrics.prediction_latency.observe(time.monotonic() - ctx.started)
