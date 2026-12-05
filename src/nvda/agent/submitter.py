"""Prediction submission: persist-before-send, retry transient failures inside the deadline, never blind-retry 4xx."""
from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Callable

from nvda.agent.logs import EvidenceLogs
from nvda.agent.source import MarketSource, Reply
from nvda.agent.store import ACCEPTED, FAILED, PENDING, Store
from nvda.metrics import Metrics
from nvda.notify import Notifier, NullNotifier

TERMINAL = {401, 403, 404, 409, 413, 422}
BASE_BACKOFF, MAX_BACKOFF, OFFLINE_ATTEMPTS = 0.5, 5.0, 3


def parse_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Submitter:
    def __init__(self, source: MarketSource, store: Store, logs: EvidenceLogs, metrics: Metrics, *,
                 sleep: Callable[[float], None] = time.sleep, now: Callable[[], datetime] = _now,
                 notifier: Notifier | None = None) -> None:
        self.source, self.store, self.logs, self.metrics = source, store, logs, metrics
        self.notifier = notifier or NullNotifier()
        self._sleep, self._now = sleep, now

    def submit(self, session_id: str, event_id: str, deadline: datetime | None) -> str:
        """Send the stored envelope until accepted, terminally refused, or out of time. Returns the final status."""
        row = self.store.get_decision(session_id, event_id)
        if row is None:
            raise KeyError(f"no persisted decision for {session_id}/{event_id}")
        if row["status"] != PENDING:
            return row["status"]
        payload = row["payload"]  # the exact envelope persisted earlier, never regenerated
        failures = 0
        while True:
            attempt = self.store.bump_attempt(session_id, event_id)
            reply = self.source.post_prediction(payload)
            self._record(event_id, attempt, payload, reply)
            if reply.ok and reply.body.get("receipt_id"):
                self.store.mark_accepted(session_id, event_id, reply.body)
                self.metrics.predictions_total.labels(status=payload["status"]).inc()
                return ACCEPTED
            self.metrics.submission_failures_total.inc()
            if reply.status in TERMINAL:
                self.store.mark_failed(session_id, event_id, f"HTTP {reply.status}: {reply.body.get('error_code')}")
                self.notifier.notify("submission", f"event {event_id} refused: HTTP {reply.status} {reply.body.get('error_code')}")
                return FAILED
            failures += 1
            delay = reply.retry_after if reply.retry_after is not None else min(BASE_BACKOFF * 2 ** (failures - 1), MAX_BACKOFF)
            if not self._can_wait(deadline, delay, failures):
                return PENDING
            self._sleep(delay)

    def _can_wait(self, deadline: datetime | None, delay: float, failures: int) -> bool:
        if deadline is None:
            return failures < OFFLINE_ATTEMPTS
        return (deadline - self._now()).total_seconds() > delay

    def _record(self, event_id: str, attempt: int, payload: dict, reply: Reply) -> None:
        error = reply.error
        if error is None and not reply.ok:
            error = f"HTTP {reply.status}: {reply.body.get('error_code', 'error')}"
        elif error is None and not reply.body.get("receipt_id"):
            error = "2xx response without receipt_id"
        self.logs.prediction_attempt(event_id=event_id, attempt_no=attempt, payload=payload, http_status=reply.status,
                                     receipt=reply.body if reply.ok else None, error=error)
