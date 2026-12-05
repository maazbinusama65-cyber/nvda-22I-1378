"""Central operational evidence: a durable outbox plus a worker that is separate from the prediction path."""
from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime
from typing import Any, Callable, Mapping

from nvda.agent.logs import EvidenceLogs, utc_now
from nvda.agent.source import MarketSource
from nvda.agent.store import Store
from nvda.agent.submitter import _now, parse_utc

MAX_ID = 128
MAX_BODY = 60 * 1024  # spec limit is 64 KiB
CENTRAL_ACTIONS = {"DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK", "PROMOTE", "REJECT", "ABSTAIN", "ERROR"}
EVIDENCE_TERMINAL = {401, 403, 409, 413, 422}
RETRY_SECONDS = 5.0


def make_evidence_id(event_id: str | None, action: str, counter: int) -> str:
    raw = f"{event_id or 'session'}-{action.lower()}-{counter}"
    if len(raw) <= MAX_ID:
        return raw
    return f"{action.lower()}-{counter}-{hashlib.sha256(raw.encode()).hexdigest()[:16]}"


def _fit(details: Mapping[str, Any]) -> dict[str, Any]:
    text = json.dumps(details, default=str)
    if len(text) <= MAX_BODY - 2048:
        return json.loads(text)
    return {"truncated": True, "original_bytes": len(text)}


class EvidenceQueue:
    """Records every action locally and (when central) queues it for upload. Never touches the network."""

    def __init__(self, store: Store, logs: EvidenceLogs, *, central: bool) -> None:
        self.store, self.logs, self.central = store, logs, central

    def record(self, action: str, outcome: str, *, event_id: str | None, model_version: str | None = None,
               details: Mapping[str, Any] | None = None, force_central: bool = False) -> str | None:
        """Log locally; return the evidence_id if queued for upload."""
        self.logs.agent_event(action, outcome, event_id=event_id, model_version=model_version, details=details)
        if not self.central or not (action in CENTRAL_ACTIONS or force_central):
            return None
        evidence_id = make_evidence_id(event_id, action, self.store.next_counter("evidence_counter"))
        payload = {"schema_version": "1.0", "roll_no": self.logs.roll_no, "session_id": self.logs.session_id,
                   "event_id": event_id, "evidence_id": evidence_id, "timestamp_utc": utc_now(), "action": action,
                   "outcome": outcome, "model_version": model_version, "details": _fit(details or {})}
        self.store.insert_evidence(self.logs.session_id, evidence_id, event_id, payload)
        return evidence_id


class EvidenceWorker:
    def __init__(self, source: MarketSource, store: Store, logs: EvidenceLogs, *,
                 cutoff: Callable[[], str | None] = lambda: None, now: Callable[[], datetime] = _now) -> None:
        self.source, self.store, self.logs, self._cutoff, self._now = source, store, logs, cutoff, now

    def drain_once(self) -> int:
        """Try each pending item once, in order; stop at the first transient failure. Returns items delivered."""
        delivered = 0
        for item in self.store.pending_evidence(self.logs.session_id):
            cutoff = parse_utc(self._cutoff())
            if cutoff is not None and self._now() > cutoff:
                self.store.finish_evidence(self.logs.session_id, item["evidence_id"], "EXPIRED", None, "evidence cutoff passed")
                continue
            self.store.evidence_attempt(self.logs.session_id, item["evidence_id"])
            reply = self.source.post_evidence(item["payload"])
            error = reply.error or (None if reply.ok else f"HTTP {reply.status}: {reply.body.get('error_code', 'error')}")
            self.logs.evidence_receipt(payload=item["payload"], http_status=reply.status,
                                       receipt=reply.body if reply.ok else None, error=error)
            if reply.ok and reply.body.get("receipt_id"):
                self.store.finish_evidence(self.logs.session_id, item["evidence_id"], "ACCEPTED", reply.body, None)
                delivered += 1
            elif reply.status in EVIDENCE_TERMINAL:
                self.store.finish_evidence(self.logs.session_id, item["evidence_id"], "REJECTED", None, error)
            else:
                break  # transient: keep it pending, retry on the next cycle
        return delivered

    def run(self, stop: threading.Event, interval: float = RETRY_SECONDS) -> None:
        while not stop.is_set():
            try:
                self.drain_once()
            except Exception:  # never let the worker die; it must keep retrying until the cutoff
                pass
            stop.wait(interval)
