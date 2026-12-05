"""In-process mock of the instructor's market API (contract v1).

`MockMarket.handle` is transport-agnostic: tests drive it through `httpx.MockTransport`, and
`server.py` exposes the very same logic over HTTP. Data is SIMULATED, never market data.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Sequence

WAITING, OPEN, CLOSED, FINISHED = "WAITING", "OPEN", "CLOSED", "FINISHED"
MAX_BODY = 64 * 1024
PREDICTION_KEYS = (
    "schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of", "target_date", "status",
    "direction", "probability_up", "model_version", "model_sha256", "trained_through", "data_sha256",
    "drift_detected", "reason_code",
)
EVIDENCE_KEYS = (
    "schema_version", "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc", "action",
    "outcome", "model_version", "details",
)
ACTIONS = ("FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK", "PROMOTE",
           "REJECT", "PREDICT", "SUBMIT", "ABSTAIN", "ERROR")
REASONS = ("OK", "INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE")
_RFC3339 = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$")


@dataclass(frozen=True)
class Response:
    status: int
    body: dict[str, Any]
    headers: Mapping[str, str] = field(default_factory=dict)


@dataclass
class Scenario:
    """Scripted misbehaviour, keyed by event index (0 = first OPEN event)."""

    # event index -> list of corruption kinds applied to that event's snapshot only
    malformed: dict[int, list[str]] = field(default_factory=dict)
    # first event index at which `date -> patch` repairs are served (permanently from then on)
    corrections: dict[int, dict[str, dict[str, Any]]] = field(default_factory=dict)
    # endpoint -> queue of faults, each (status, retry_after or None); consumed one per request
    faults: dict[str, list[tuple[int, int | None]]] = field(default_factory=dict)


def _utc(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


class MockMarket:
    def __init__(
        self,
        bars: Sequence[Mapping[str, Any]],
        *,
        warmup_rows: int,
        n_events: int,
        roll_no: str = "22I-0000",
        token: str = "mock-token",
        session_id: str = "mock-session",
        symbol: str = "NVDA",
        poll_seconds: int | None = 1,
        event_window_seconds: float = 90.0,
        scenario: Scenario | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if warmup_rows + n_events + 1 > len(bars):
            raise ValueError("need warmup_rows + n_events + 1 bars (the last event's target bar)")
        self.full = [dict(b) for b in bars]
        self.warmup, self.n_events = warmup_rows, n_events
        self.roll_no, self.token, self.session_id, self.symbol = roll_no, token, session_id, symbol
        self.poll_seconds, self.window = poll_seconds, event_window_seconds
        self.scenario = scenario or Scenario()
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.lock = threading.RLock()
        self.index = -1  # -1 = WAITING
        self.phase = WAITING
        self.deadline: datetime | None = None
        self.evidence_deadline: datetime | None = None
        self.predictions: dict[str, dict[str, Any]] = {}  # event_id -> {"payload", "receipt"}
        self.evidence: dict[str, dict[str, Any]] = {}  # evidence_id -> {"payload", "receipt"}
        self.requests: list[tuple[str, str]] = []
        self._fault_counts: dict[str, int] = {}

    # ------------------------------------------------------------------ control

    def event_id(self, index: int) -> str:
        return f"evt-{index + 1:04d}"

    def release_next(self) -> None:
        """Instructor releases the next completed session (opens the event window)."""
        with self.lock:
            if self.phase == FINISHED:
                return
            if self.index + 1 >= self.n_events:
                self.finish()
                return
            self.index += 1
            self.phase = OPEN
            self.deadline = self.clock() + timedelta(seconds=self.window)

    def close_event(self) -> None:
        with self.lock:
            if self.phase == OPEN:
                self.phase = CLOSED

    def finish(self) -> None:
        with self.lock:
            self.phase = FINISHED
            self.deadline = None
            self.evidence_deadline = self.clock() + timedelta(minutes=10)

    def tick(self) -> None:
        with self.lock:
            if self.phase == OPEN and self.deadline is not None and self.clock() > self.deadline:
                self.phase = CLOSED

    # --------------------------------------------------------------- data views

    def _visible_count(self) -> int:
        if self.phase == WAITING:
            return self.warmup
        if self.phase == FINISHED:
            return self.warmup + self.n_events + 1
        return self.warmup + self.index + 1

    def snapshot(self, limit: int) -> list[dict[str, Any]]:
        rows = copy.deepcopy(self.full[: self._visible_count()])
        if self.index >= 0:
            for first, patches in sorted(self.scenario.corrections.items()):
                if self.index >= first:
                    for row in rows:
                        row.update(patches.get(row["date"], {}))
            for kind in self.scenario.malformed.get(self.index, []):
                self._corrupt(rows, kind)
        return rows[-limit:]

    @staticmethod
    def _corrupt(rows: list[dict[str, Any]], kind: str) -> None:
        if kind == "null_close":
            rows[-1]["close"] = None
        elif kind == "duplicate_date":
            rows.insert(-1, {**rows[-5], "close": rows[-5]["close"] * 1.01})  # conflicting copy of an earlier date
        elif kind == "negative_volume":
            rows[-2]["volume"] = -5
        elif kind == "bad_ohlc":
            rows[-1]["high"] = rows[-1]["low"] * 0.5
        else:
            raise ValueError(f"unknown corruption: {kind}")

    # -------------------------------------------------------------------- http

    def handle(self, method: str, path: str, query: Mapping[str, str], headers: Mapping[str, str], body: bytes) -> Response:
        with self.lock:
            self.tick()
            self.requests.append((method, path))
            lowered = {k.lower(): v for k, v in headers.items()}
            if lowered.get("authorization") != f"Bearer {self.token}":
                return self._error(401, "UNAUTHORIZED", "invalid credentials")
            key = path
            fault = self._next_fault(key)
            if fault is not None:
                status, retry = fault
                return self._error(status, "TRANSIENT", "scripted fault", {"Retry-After": str(retry)} if retry else {})
            if method == "GET" and path == "/v1/session":
                return Response(200, self._session())
            if method == "GET" and path == "/v1/bars":
                return self._bars(query)
            if method == "POST" and path == "/v1/predictions":
                return self._post(body, PREDICTION_KEYS, self._validate_prediction, self.predictions, "event_id")
            if method == "POST" and path == "/v1/agent-events":
                return self._post(body, EVIDENCE_KEYS, self._validate_evidence, self.evidence, "evidence_id")
            return self._error(404, "NOT_FOUND", path)

    def _next_fault(self, path: str) -> tuple[int, int | None] | None:
        queue = self.scenario.faults.get(path, [])
        used = self._fault_counts.get(path, 0)
        if used < len(queue):
            self._fault_counts[path] = used + 1
            return queue[used]
        return None

    @staticmethod
    def _error(status: int, code: str, message: str, headers: Mapping[str, str] | None = None) -> Response:
        return Response(status, {"error_code": code, "message": message}, headers or {})

    def _session(self) -> dict[str, Any]:
        live = self.index >= 0 and self.phase in (OPEN, CLOSED)
        as_of = self.full[self.warmup + self.index]["date"] if live else None
        nxt = self.full[self.warmup + self.index + 1]["date"] if live else None
        if self.phase == FINISHED:
            as_of = self.full[self.warmup + self.n_events]["date"]
        return {
            "session_id": self.session_id,
            "symbol": self.symbol,
            "mode": "REPLAY",
            "phase": self.phase,
            "as_of": as_of,
            "next_session": nxt,
            "event_id": self.event_id(self.index) if live else None,
            "deadline_utc": _utc(self.deadline) if live and self.deadline else None,
            "poll_seconds": self.poll_seconds,
            "evidence_deadline_utc": _utc(self.evidence_deadline) if self.evidence_deadline else None,
        }

    def _bars(self, query: Mapping[str, str]) -> Response:
        try:
            limit = int(query.get("limit", "750"))
        except ValueError:
            return self._error(422, "INVALID_LIMIT", "limit must be an integer")
        if not 1 <= limit <= 1500:
            return self._error(422, "INVALID_LIMIT", "limit must be 1-1500")
        session = self._session()
        live = self.phase in (OPEN, CLOSED)
        return Response(200, {
            "session_id": self.session_id,
            "event_id": session["event_id"] if live else None,
            "as_of": session["as_of"] if self.phase != WAITING else None,
            "bars": self.snapshot(limit),
        })

    # ------------------------------------------------------------ POST shared

    def _post(self, body: bytes, keys: Sequence[str], validate: Callable[[dict[str, Any]], Response | None],
              store: dict[str, dict[str, Any]], store_key: str) -> Response:
        if len(body) > MAX_BODY:
            return self._error(413, "TOO_LARGE", "body exceeds 64 KiB")
        try:
            payload = json.loads(body)
        except ValueError:
            return self._error(422, "INVALID_JSON", "body is not JSON")
        if not isinstance(payload, dict) or any(k not in payload for k in keys):
            return self._error(422, "INVALID_SCHEMA", f"required keys: {', '.join(keys)}")
        if payload["schema_version"] != "1.0":
            return self._error(422, "INVALID_SCHEMA", "schema_version must be 1.0")
        if payload["roll_no"] != self.roll_no:
            return self._error(403, "IDENTITY_MISMATCH", "roll_no does not match credentials")
        if payload["session_id"] != self.session_id:
            return self._error(409, "SESSION_MISMATCH", "session_id mismatch")
        problem = validate(payload)
        if problem is not None:
            return problem
        existing = store.get(payload[store_key])
        if existing is not None:
            if existing["payload"] == payload:
                return Response(200, existing["receipt"])
            return self._error(409, "CONFLICT", "conflicting resubmission")
        return self._accept(payload, store, store_key)

    def _accept(self, payload: dict[str, Any], store: dict[str, dict[str, Any]], store_key: str) -> Response:
        if store is self.predictions:
            current = self.event_id(self.index) if self.index >= 0 else None
            if self.phase != OPEN or payload["event_id"] != current:
                return self._error(409, "EVENT_CLOSED", "event is closed or stale")
        raw = f"{payload['session_id']}|{payload[store_key]}|{len(store)}".encode()
        receipt = {"receipt_id": hashlib.sha256(raw).hexdigest()[:32], "accepted_at": _utc(self.clock()), "status": "ACCEPTED"}
        store[payload[store_key]] = {"payload": payload, "receipt": receipt}
        return Response(201, receipt)

    def _validate_prediction(self, p: dict[str, Any]) -> Response | None:
        bad = lambda msg: self._error(422, "INVALID_PAYLOAD", msg)  # noqa: E731
        if p["status"] == "PREDICTED":
            prob = p["probability_up"]
            if isinstance(prob, bool) or not isinstance(prob, (int, float)) or not 0 <= prob <= 1 or prob != prob:
                return bad("probability_up must be a number in [0,1]")
            if p["direction"] != ("UP" if prob > 0.5 else "DOWN"):
                return bad("direction inconsistent with probability_up")
            if p["reason_code"] != "OK":
                return bad("PREDICTED requires reason_code OK")
        elif p["status"] == "ABSTAINED":
            if p["direction"] is not None or p["probability_up"] is not None:
                return bad("ABSTAINED requires null direction and probability_up")
            if p["reason_code"] not in REASONS[1:]:
                return bad("invalid abstention reason_code")
        else:
            return bad("status must be PREDICTED or ABSTAINED")
        if not isinstance(p["drift_detected"], bool):
            return bad("drift_detected must be boolean")
        if self.index >= 0:
            live_as_of = self.full[self.warmup + self.index]["date"]
            live_target = self.full[self.warmup + self.index + 1]["date"]
            if p["as_of"] != live_as_of or p["target_date"] != live_target:
                return bad("as_of/target_date do not match the event")
        return None

    def _validate_evidence(self, p: dict[str, Any]) -> Response | None:
        bad = lambda msg: self._error(422, "INVALID_PAYLOAD", msg)  # noqa: E731
        eid = p["evidence_id"]
        if not isinstance(eid, str) or not 1 <= len(eid) <= 128:
            return bad("evidence_id must be a non-empty string of at most 128 characters")
        if p["action"] not in ACTIONS:
            return bad("unknown action")
        if not isinstance(p["outcome"], str) or not p["outcome"]:
            return bad("outcome must be a non-empty string")
        if not isinstance(p["details"], dict):
            return bad("details must be an object")
        if p["model_version"] is not None and not isinstance(p["model_version"], str):
            return bad("model_version must be string or null")
        if not isinstance(p["timestamp_utc"], str) or not _RFC3339.match(p["timestamp_utc"]):
            return bad("timestamp_utc must be RFC3339 UTC")
        released = {self.event_id(i) for i in range(self.index + 1)}
        if p["event_id"] is not None and p["event_id"] not in released:
            return self._error(409, "UNKNOWN_EVENT", "event_id was never released")
        return None
