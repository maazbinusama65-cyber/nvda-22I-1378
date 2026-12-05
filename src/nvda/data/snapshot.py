"""Canonical snapshot hashing and authoritative-snapshot merging."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

from nvda.data.validate import Bar, ValidationResult


class CanonicalizationError(ValueError):
    """The received bars cannot be serialised canonically (for example NaN)."""


def _date_key(bar: Mapping[str, Any]) -> str:
    value = bar.get("date") if isinstance(bar, Mapping) else None
    return value if isinstance(value, str) else ""


def canonical_json(bars: Sequence[Mapping[str, Any]]) -> str:
    """Spec reference: bars sorted by date (stable), sorted keys, compact, UTF-8, no NaN."""
    ordered = sorted(bars, key=_date_key)  # sorted() is stable for duplicate dates
    try:
        return json.dumps(
            ordered,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise CanonicalizationError(str(exc)) from exc


def canonical_sha256(bars: Sequence[Mapping[str, Any]]) -> str:
    """Lowercase SHA-256 hex of the canonical snapshot."""
    return hashlib.sha256(canonical_json(bars).encode("utf-8")).hexdigest()


def safe_canonical_sha256(bars: Sequence[Mapping[str, Any]]) -> str | None:
    """Like canonical_sha256 but None on failure (allowed only for INVALID_DATA abstentions)."""
    try:
        return canonical_sha256(bars)
    except CanonicalizationError:
        return None


def merge_history(history: Sequence[Bar], snapshot: ValidationResult) -> tuple[Bar, ...]:
    """Combine retained valid history with the latest snapshot without mutating either.

    The snapshot is authoritative for every date it mentions, valid or not: a malformed
    snapshot row is excluded rather than silently repaired from older data.
    """
    kept = [bar for bar in history if bar["date"] not in snapshot.seen_dates]
    return tuple(sorted([*kept, *snapshot.clean], key=lambda bar: bar["date"]))
