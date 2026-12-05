"""Durable agent state in SQLite: decisions (persist-before-send), evidence outbox, history, outcomes.

The unique key (session_id, event_id) is what makes "one accepted decision per event" survive restarts.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Mapping

PENDING, ACCEPTED, FAILED = "PENDING", "ACCEPTED", "FAILED"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions(
  session_id TEXT NOT NULL, event_id TEXT NOT NULL, payload TEXT NOT NULL, status TEXT NOT NULL,
  receipt TEXT, attempts INTEGER NOT NULL DEFAULT 0, error TEXT, created_utc TEXT NOT NULL, seq INTEGER,
  PRIMARY KEY(session_id, event_id));
CREATE TABLE IF NOT EXISTS evidence(
  session_id TEXT NOT NULL, evidence_id TEXT NOT NULL, event_id TEXT, payload TEXT NOT NULL, status TEXT NOT NULL,
  receipt TEXT, attempts INTEGER NOT NULL DEFAULT 0, error TEXT,
  PRIMARY KEY(session_id, evidence_id));
CREATE TABLE IF NOT EXISTS bars(date TEXT PRIMARY KEY, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS predictions(
  session_id TEXT NOT NULL, as_of TEXT NOT NULL, target_date TEXT NOT NULL, probability_up REAL NOT NULL,
  PRIMARY KEY(session_id, as_of));
CREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class Store:
    def __init__(self, path: str | Path) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _run(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._db.execute(sql, args)

    # ----------------------------------------------------------------- decisions

    def insert_decision(self, session_id: str, event_id: str, payload: Mapping[str, Any], created_utc: str) -> bool:
        """Persist the envelope before sending. Returns False if one already exists (it is never replaced)."""
        with self._lock:
            seq = self._run("SELECT COALESCE(MAX(seq),0)+1 FROM decisions").fetchone()[0]
            cur = self._run(
                "INSERT OR IGNORE INTO decisions(session_id,event_id,payload,status,created_utc,seq) VALUES(?,?,?,?,?,?)",
                (session_id, event_id, json.dumps(payload, sort_keys=True), PENDING, created_utc, seq),
            )
            return cur.rowcount == 1

    def get_decision(self, session_id: str, event_id: str) -> dict[str, Any] | None:
        row = self._run("SELECT * FROM decisions WHERE session_id=? AND event_id=?", (session_id, event_id)).fetchone()
        return self._decision(row)

    def latest_decision(self, session_id: str | None = None) -> dict[str, Any] | None:
        sql, args = "SELECT * FROM decisions", ()
        if session_id is not None:
            sql, args = sql + " WHERE session_id=?", (session_id,)
        return self._decision(self._run(sql + " ORDER BY seq DESC LIMIT 1", args).fetchone())

    def pending_decisions(self, session_id: str) -> list[dict[str, Any]]:
        rows = self._run("SELECT * FROM decisions WHERE session_id=? AND status=? ORDER BY seq", (session_id, PENDING)).fetchall()
        return [self._decision(r) for r in rows]

    def count_decisions(self, session_id: str, status: str = ACCEPTED) -> int:
        return self._run("SELECT COUNT(*) FROM decisions WHERE session_id=? AND status=?", (session_id, status)).fetchone()[0]

    def bump_attempt(self, session_id: str, event_id: str) -> int:
        self._run("UPDATE decisions SET attempts=attempts+1 WHERE session_id=? AND event_id=?", (session_id, event_id))
        return self._run("SELECT attempts FROM decisions WHERE session_id=? AND event_id=?", (session_id, event_id)).fetchone()[0]

    def mark_accepted(self, session_id: str, event_id: str, receipt: Mapping[str, Any]) -> None:
        self._run(
            "UPDATE decisions SET status=?, receipt=?, error=NULL WHERE session_id=? AND event_id=? AND status!=?",
            (ACCEPTED, json.dumps(receipt, sort_keys=True), session_id, event_id, ACCEPTED),
        )

    def mark_failed(self, session_id: str, event_id: str, error: str) -> None:
        self._run(
            "UPDATE decisions SET status=?, error=? WHERE session_id=? AND event_id=? AND status=?",
            (FAILED, error, session_id, event_id, PENDING),
        )

    @staticmethod
    def _decision(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        out["payload"] = json.loads(out["payload"])
        out["receipt"] = json.loads(out["receipt"]) if out["receipt"] else None
        return out

    # ------------------------------------------------------------------ evidence

    def next_counter(self, name: str) -> int:
        with self._lock:
            value = int(self.get_kv(name, "0")) + 1
            self.set_kv(name, str(value))
            return value

    def insert_evidence(self, session_id: str, evidence_id: str, event_id: str | None, payload: Mapping[str, Any]) -> bool:
        cur = self._run(
            "INSERT OR IGNORE INTO evidence(session_id,evidence_id,event_id,payload,status) VALUES(?,?,?,?,?)",
            (session_id, evidence_id, event_id, json.dumps(payload, sort_keys=True), PENDING),
        )
        return cur.rowcount == 1

    def pending_evidence(self, session_id: str, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._run(
            "SELECT * FROM evidence WHERE session_id=? AND status=? ORDER BY rowid LIMIT ?", (session_id, PENDING, limit)
        ).fetchall()
        return [{**dict(r), "payload": json.loads(r["payload"])} for r in rows]

    def count_evidence(self, session_id: str, status: str) -> int:
        return self._run("SELECT COUNT(*) FROM evidence WHERE session_id=? AND status=?", (session_id, status)).fetchone()[0]

    def evidence_attempt(self, session_id: str, evidence_id: str) -> int:
        self._run("UPDATE evidence SET attempts=attempts+1 WHERE session_id=? AND evidence_id=?", (session_id, evidence_id))
        return self._run("SELECT attempts FROM evidence WHERE session_id=? AND evidence_id=?", (session_id, evidence_id)).fetchone()[0]

    def finish_evidence(self, session_id: str, evidence_id: str, status: str, receipt: Mapping[str, Any] | None, error: str | None) -> None:
        self._run(
            "UPDATE evidence SET status=?, receipt=?, error=? WHERE session_id=? AND evidence_id=?",
            (status, json.dumps(receipt, sort_keys=True) if receipt else None, error, session_id, evidence_id),
        )

    # ---------------------------------------------------------- history & labels

    def load_history(self) -> list[dict[str, Any]]:
        return [json.loads(r["body"]) for r in self._run("SELECT body FROM bars ORDER BY date").fetchall()]

    def replace_history(self, bars: list[Mapping[str, Any]]) -> None:
        with self._lock:
            self._run("BEGIN")
            try:
                self._run("DELETE FROM bars")
                for bar in bars:
                    self._run("INSERT INTO bars(date,body) VALUES(?,?)", (bar["date"], json.dumps(dict(bar), sort_keys=True)))
                self._run("COMMIT")
            except Exception:
                self._run("ROLLBACK")
                raise

    def record_prediction(self, session_id: str, as_of: str, target_date: str, probability_up: float) -> None:
        self._run(
            "INSERT OR IGNORE INTO predictions(session_id,as_of,target_date,probability_up) VALUES(?,?,?,?)",
            (session_id, as_of, target_date, probability_up),
        )

    def predictions(self, session_id: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self._run("SELECT * FROM predictions WHERE session_id=? ORDER BY as_of", (session_id,)).fetchall()]

    # ------------------------------------------------------------------------ kv

    def get_kv(self, key: str, default: str | None = None) -> str | None:
        row = self._run("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    def set_kv(self, key: str, value: str) -> None:
        self._run("INSERT INTO kv(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))

    def delete_kv(self, key: str) -> None:
        self._run("DELETE FROM kv WHERE key=?", (key,))
