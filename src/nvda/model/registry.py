"""File-based model registry with an append-only audit log and rollback.

Layout::

    <root>/versions/<version>/model.joblib + model.json   immutable once written
    <root>/current.json                                   what serves now (pins the model hash)
    <root>/promotions.jsonl                               PROMOTE / REJECT / BLOCKED / ROLLBACK records
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from nvda.model.persist import load_manifest, load_model, save_model

_VERSION = re.compile(r"^nvda-v(\d+)$")


class RegistryError(RuntimeError):
    """Invalid registry operation (unknown version, nothing to roll back to, nothing serving)."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class ModelRegistry:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.versions_dir = self.root / "versions"
        self.current_path = self.root / "current.json"
        self.log_path = self.root / "promotions.jsonl"

    # ------------------------------------------------------------- versions

    def model_path(self, version: str) -> Path:
        return self.versions_dir / version / "model.joblib"

    def next_version(self) -> str:
        numbers = [
            int(m.group(1))
            for entry in (self.versions_dir.iterdir() if self.versions_dir.is_dir() else [])
            if (m := _VERSION.match(entry.name))
        ]
        return f"nvda-v{max(numbers, default=0) + 1}"

    def add_version(
        self,
        version: str,
        model: object,
        *,
        trained_through: str,
        data_sha256: str | None,
        feature_columns: Sequence[str],
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Store a model as a new immutable version. Does not change what is serving."""
        if self.model_path(version).exists():
            raise RegistryError(f"version already exists: {version}")
        return save_model(
            model,
            self.model_path(version),
            model_version=version,
            trained_through=trained_through,
            data_sha256=data_sha256,
            feature_columns=feature_columns,
            extra=extra,
        )

    # -------------------------------------------------------------- serving

    def current(self) -> dict[str, Any] | None:
        if not self.current_path.is_file():
            return None
        return json.loads(self.current_path.read_text(encoding="utf-8"))

    def load_current(self) -> tuple[object, dict[str, Any]]:
        """Load the serving model, pinned to the hash recorded when it was promoted."""
        current = self.current()
        if current is None:
            raise RegistryError("no model is serving")
        path = self.model_path(current["version"])
        model = load_model(path, expected_sha256=current["model_sha256"])
        return model, load_manifest(path)

    def _write_current(self, version: str, history: list[str]) -> None:
        payload = {
            "version": version,
            "model_sha256": load_manifest(self.model_path(version))["model_sha256"],
            "history": history,
            "updated_utc": _utc_now(),
        }
        self.root.mkdir(parents=True, exist_ok=True)
        temp = self.current_path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temp, self.current_path)  # atomic: readers see the old or the new model, never half

    # ---------------------------------------------------------- transitions

    def promote(self, version: str, record: Mapping[str, Any]) -> None:
        if not self.model_path(version).is_file():
            raise RegistryError(f"unknown version: {version}")
        current = self.current()
        history = [*(current["history"] if current else []), version]
        self._write_current(version, history)
        self._append(
            {
                "action": "PROMOTE",
                "candidate_version": version,
                "incumbent_version": current["version"] if current else None,
                **record,
            }
        )

    def reject(self, version: str | None, record: Mapping[str, Any]) -> None:
        current = self.current()
        self._append(
            {
                "action": "REJECT",
                "candidate_version": version,
                "incumbent_version": current["version"] if current else None,
                **record,
            }
        )

    def block(self, record: Mapping[str, Any]) -> None:
        current = self.current()
        self._append({"action": "BLOCKED", "incumbent_version": current["version"] if current else None, **record})

    def rollback(self, reason: str) -> str:
        current = self.current()
        if current is None or len(current["history"]) < 2:
            raise RegistryError("no previous model to roll back to")
        history = current["history"][:-1]
        restored = history[-1]
        self._write_current(restored, history)
        self._append({"action": "ROLLBACK", "from_version": current["version"], "to_version": restored, "reason": reason})
        return restored

    # ------------------------------------------------------------ audit log

    def _append(self, record: Mapping[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        entry = {"timestamp_utc": _utc_now(), **record}
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, sort_keys=True, allow_nan=False) + "\n")

    def history(self) -> list[dict[str, Any]]:
        if not self.log_path.is_file():
            return []
        return [json.loads(line) for line in self.log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
