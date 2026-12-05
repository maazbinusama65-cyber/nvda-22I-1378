"""Is the visible data safe to predict from? Only unsafe cases abstain; ordinary uncertainty never does."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from nvda.data.validate import ValidationResult
from nvda.features import WARMUP_ROWS, build_features

OK, INVALID_DATA, INSUFFICIENT_DATA = "OK", "INVALID_DATA", "INSUFFICIENT_DATA"
# Features look back at most WARMUP_ROWS + 1 rows; a malformed row inside that span distorts them.
FEATURE_SPAN = WARMUP_ROWS + 2


@dataclass(frozen=True)
class Assessment:
    verdict: str
    reasons: tuple[str, ...]


def assess(validation: ValidationResult, merged: Sequence[dict[str, Any]], as_of: str) -> Assessment:
    if not merged or merged[-1]["date"] != as_of:
        return Assessment(INVALID_DATA, ("AS_OF_BAR_MISSING_OR_MALFORMED",))

    seen = sorted(validation.seen_dates)
    window_start = seen[-FEATURE_SPAN] if len(seen) >= FEATURE_SPAN else (seen[0] if seen else as_of)
    reasons = []
    for issue in validation.errors:
        if issue.date is None:
            reasons.append(f"{issue.code}:UNDATED_ROW")
        elif issue.date >= window_start:
            reasons.append(f"{issue.code}:{issue.date}")
    if reasons:
        return Assessment(INVALID_DATA, tuple(dict.fromkeys(reasons))[:10])

    if len(merged) <= WARMUP_ROWS or not build_features(merged).iloc[-1].notna().all():
        return Assessment(INSUFFICIENT_DATA, (f"ROWS={len(merged)}<{WARMUP_ROWS + 1}",))
    return Assessment(OK, ())
