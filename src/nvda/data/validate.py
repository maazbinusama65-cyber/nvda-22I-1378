"""Row- and series-level validation for NVDA daily bars.

Policy: reject unsafe rows with a recorded reason, never repair or fabricate values.
Callers decide what a rejection means (for example an INVALID_DATA abstention).
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date as _date
from typing import Any, Iterable, Literal

PRICE_FIELDS = ("open", "high", "low", "close")
REQUIRED_FIELDS = ("date", *PRICE_FIELDS, "volume")

_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

Severity = Literal["error", "warning"]
Bar = dict[str, Any]


@dataclass(frozen=True)
class Issue:
    """One validation finding. `index` is the input row position (None for series-level)."""

    code: str
    detail: str
    severity: Severity = "error"
    index: int | None = None
    date: str | None = None


@dataclass(frozen=True)
class ValidationResult:
    clean: tuple[Bar, ...]
    issues: tuple[Issue, ...]
    seen_dates: frozenset[str]
    total_rows: int

    @property
    def errors(self) -> tuple[Issue, ...]:
        return tuple(i for i in self.issues if i.severity == "error")

    @property
    def warnings(self) -> tuple[Issue, ...]:
        return tuple(i for i in self.issues if i.severity == "warning")

    @property
    def ok(self) -> bool:
        return not self.errors


def _parse_date(value: Any) -> str | None:
    if not isinstance(value, str) or not _ISO_DATE.match(value):
        return None
    try:
        _date.fromisoformat(value)
    except ValueError:
        return None
    return value


def _number(value: Any) -> tuple[float | None, str | None]:
    """Return (number, error_code). Booleans and strings are not numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, "NOT_NUMERIC"
    number = float(value)
    if not math.isfinite(number):
        return None, "NON_FINITE"
    return number, None


def _validate_row(record: Any) -> tuple[Bar | None, str | None, list[tuple[str, str]]]:
    """Validate one record. Returns (clean bar or None, parsed date or None, problems)."""
    if not isinstance(record, dict):
        return None, None, [("NOT_A_MAPPING", f"expected an object, got {type(record).__name__}")]

    problems: list[tuple[str, str]] = []
    parsed_date = _parse_date(record.get("date"))
    if parsed_date is None:
        problems.append(("BAD_DATE", f"invalid ISO date: {record.get('date')!r}"))

    prices: dict[str, float] = {}
    for field in PRICE_FIELDS:
        value = record.get(field)
        if value is None:
            problems.append(("MISSING_FIELD", f"{field} is missing or null"))
            continue
        number, error = _number(value)
        if error:
            problems.append((error, f"{field}={value!r}"))
        elif number <= 0:
            problems.append(("NON_POSITIVE_PRICE", f"{field}={number}"))
        else:
            prices[field] = number

    volume = record.get("volume")
    clean_volume: int | None = None
    if volume is None:
        problems.append(("MISSING_FIELD", "volume is missing or null"))
    else:
        number, error = _number(volume)
        if error or number < 0 or number != int(number):
            problems.append(("BAD_VOLUME", f"volume={volume!r} must be a non-negative integer"))
        else:
            clean_volume = int(number)

    if len(prices) == len(PRICE_FIELDS):
        o, h, low, c = (prices[f] for f in PRICE_FIELDS)
        if not (low <= o <= h and low <= c <= h):
            problems.append(("OHLC_INCONSISTENT", f"open={o} high={h} low={low} close={c}"))

    if problems:
        return None, parsed_date, problems
    return (
        {"date": parsed_date, **prices, "volume": clean_volume},
        parsed_date,
        [],
    )


def validate_records(records: Iterable[Any]) -> ValidationResult:
    """Validate a snapshot of raw bar records. Inputs are never mutated."""
    rows = list(records)
    issues: list[Issue] = []
    candidates: list[tuple[int, str, Bar | None]] = []

    for index, record in enumerate(rows):
        bar, parsed_date, problems = _validate_row(record)
        shown = parsed_date or (record.get("date") if isinstance(record, dict) else None)
        shown = shown if isinstance(shown, str) else None
        issues.extend(Issue(code, detail, "error", index, shown) for code, detail in problems)
        if parsed_date is not None:
            candidates.append((index, parsed_date, bar))

    seen_dates = frozenset(d for _, d, _ in candidates)

    by_date: dict[str, list[tuple[int, Bar | None]]] = defaultdict(list)
    for index, parsed_date, bar in candidates:
        by_date[parsed_date].append((index, bar))

    kept: list[Bar] = []
    for parsed_date, group in by_date.items():
        if len(group) == 1:
            if group[0][1] is not None:
                kept.append(group[0][1])
            continue
        bars = [b for _, b in group]
        identical = None not in bars and all(b == bars[0] for b in bars)
        if identical:
            kept.append(bars[0])
            issues.append(
                Issue("DUPLICATE_DATE", f"{len(group)} identical rows collapsed", "warning", group[1][0], parsed_date)
            )
        else:
            issues.append(
                Issue("DUPLICATE_DATE", f"{len(group)} conflicting rows dropped", "error", group[0][0], parsed_date)
            )

    kept.sort(key=lambda b: b["date"])

    valid_input_dates = [d for _, d, _ in candidates]
    if valid_input_dates != sorted(valid_input_dates):
        issues.append(Issue("OUT_OF_ORDER", "rows were not in ascending date order; sorted", "warning"))

    return ValidationResult(
        clean=tuple(kept),
        issues=tuple(issues),
        seen_dates=seen_dates,
        total_rows=len(rows),
    )
