"""Where the agent gets sessions/bars and sends decisions: the instructor API (replay) or a local stand-in (offline).

The offline source never opens a socket, so offline mode cannot contact the instructor API.
"""
from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Mapping, Protocol, Sequence

import httpx

from nvda.data.synth import business_days


@dataclass(frozen=True)
class Reply:
    """HTTP-like result. `status` is None for transport errors (timeout, refused, DNS)."""

    status: int | None
    body: dict[str, Any] = field(default_factory=dict)
    retry_after: float | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.status is not None and 200 <= self.status < 300


class MarketSource(Protocol):
    def get_session(self) -> Reply: ...
    def get_bars(self, limit: int) -> Reply: ...
    def post_prediction(self, payload: Mapping[str, Any]) -> Reply: ...
    def post_evidence(self, payload: Mapping[str, Any]) -> Reply: ...


def _retry_after(headers: Mapping[str, str]) -> float | None:
    raw = headers.get("retry-after")
    try:
        return max(0.0, float(raw)) if raw is not None else None
    except ValueError:
        return None


class HttpSource:
    """Bearer-authenticated client for the v1 contract. The token is never logged or returned."""

    def __init__(self, base_url: str, token: str, *, timeout: float = 10.0, transport: httpx.BaseTransport | None = None) -> None:
        self._client = httpx.Client(base_url=base_url, timeout=timeout, transport=transport,
                                    headers={"Authorization": f"Bearer {token}"})

    def close(self) -> None:
        self._client.close()

    def _call(self, method: str, path: str, **kwargs: Any) -> Reply:
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            return Reply(None, error=f"{type(exc).__name__}: {exc}".replace(self._client.headers.get("authorization", "\0"), "***"))
        try:
            body = response.json()
        except ValueError:
            body = {}
        return Reply(response.status_code, body if isinstance(body, dict) else {}, _retry_after(response.headers))

    def get_session(self) -> Reply:
        return self._call("GET", "/v1/session")

    def get_bars(self, limit: int) -> Reply:
        return self._call("GET", "/v1/bars", params={"limit": limit})

    def post_prediction(self, payload: Mapping[str, Any]) -> Reply:
        return self._call("POST", "/v1/predictions", json=dict(payload))

    def post_evidence(self, payload: Mapping[str, Any]) -> Reply:
        return self._call("POST", "/v1/agent-events", json=dict(payload))


class OfflineSource:
    """Local stand-in built from the development CSV: one OPEN event for the last bar, receipts issued locally."""

    def __init__(self, bars: Sequence[Mapping[str, Any]], session_id: str, poll_seconds: float) -> None:
        if not bars:
            raise ValueError("offline source needs at least one bar")
        self._bars = [dict(b) for b in bars]
        self._session_id = session_id or "offline"
        self._poll = poll_seconds
        self._receipts: dict[str, tuple[str, dict[str, Any]]] = {}
        self._lock = threading.Lock()
        last = date.fromisoformat(self._bars[-1]["date"])
        # Offline has no instructor calendar: next weekday is a stated approximation (never used in replay).
        self._next = business_days(last + timedelta(days=1), 1)[0].isoformat()

    @property
    def event_id(self) -> str:
        return f"offline-{self._bars[-1]['date']}"

    def get_session(self) -> Reply:
        return Reply(200, {"session_id": self._session_id, "symbol": "NVDA", "mode": "OFFLINE", "phase": "OPEN",
                           "as_of": self._bars[-1]["date"], "next_session": self._next, "event_id": self.event_id,
                           "deadline_utc": None, "poll_seconds": self._poll, "evidence_deadline_utc": None})

    def get_bars(self, limit: int) -> Reply:
        return Reply(200, {"session_id": self._session_id, "event_id": self.event_id, "as_of": self._bars[-1]["date"],
                           "bars": self._bars[-limit:]})

    def post_prediction(self, payload: Mapping[str, Any]) -> Reply:
        text = json.dumps(dict(payload), sort_keys=True)
        with self._lock:
            known = self._receipts.get(payload["event_id"])
            if known is None:
                receipt = {"receipt_id": hashlib.sha256(text.encode()).hexdigest()[:32], "accepted_at": "offline", "status": "ACCEPTED"}
                self._receipts[payload["event_id"]] = (text, receipt)
                return Reply(201, receipt)
            return Reply(200, known[1]) if known[0] == text else Reply(409, {"error_code": "CONFLICT"})

    def post_evidence(self, payload: Mapping[str, Any]) -> Reply:  # pragma: no cover - evidence is never sent offline
        raise RuntimeError("offline mode must not send central evidence")
