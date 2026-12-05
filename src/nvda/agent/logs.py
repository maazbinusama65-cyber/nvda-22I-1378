"""Append-only JSON Lines evidence logs (UTF-8, one object per line, never containing tokens)."""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

ACTIONS = ("FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK", "PROMOTE",
           "REJECT", "PREDICT", "SUBMIT", "ABSTAIN", "ERROR")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class JsonlLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: Mapping[str, Any]) -> None:
        line = json.dumps(record, sort_keys=True, ensure_ascii=False, default=str)
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def read(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        return [json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()]


class EvidenceLogs:
    """The three required logs under the evidence directory."""

    def __init__(self, root: str | Path, roll_no: str, session_id: str) -> None:
        self.root = Path(root)
        self.roll_no, self.session_id = roll_no, session_id
        self.agent_events = JsonlLog(self.root / "agent_events.jsonl")
        self.predictions = JsonlLog(self.root / "predictions.jsonl")
        self.receipts = JsonlLog(self.root / "agent_receipts.jsonl")

    def agent_event(self, action: str, outcome: str, *, event_id: str | None, model_version: str | None = None,
                    details: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if action not in ACTIONS:
            raise ValueError(f"unknown action {action}")
        record = {"timestamp_utc": utc_now(), "roll_no": self.roll_no, "session_id": self.session_id, "event_id": event_id,
                  "action": action, "outcome": outcome, "model_version": model_version, "details": dict(details or {})}
        self.agent_events.append(record)
        return record

    def prediction_attempt(self, *, event_id: str, attempt_no: int, payload: Mapping[str, Any], http_status: int | None,
                           receipt: Mapping[str, Any] | None, error: str | None) -> None:
        self.predictions.append({"timestamp_utc": utc_now(), "roll_no": self.roll_no, "session_id": self.session_id,
                                 "event_id": event_id, "attempt_no": attempt_no, "payload": dict(payload),
                                 "http_status": http_status, "receipt": dict(receipt) if receipt else None, "error": error})

    def evidence_receipt(self, *, payload: Mapping[str, Any], http_status: int | None, receipt: Mapping[str, Any] | None,
                         error: str | None) -> None:
        self.receipts.append({"timestamp_utc": utc_now(), "payload": dict(payload), "http_status": http_status,
                              "receipt": dict(receipt) if receipt else None, "error": error})
