"""CSV ingestion for the instructor-supplied development dataset."""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

from nvda.data.validate import REQUIRED_FIELDS, ValidationResult, validate_records

_INTEGER = re.compile(r"^[+-]?\d+$")


class DatasetFormatError(ValueError):
    """The file is unusable as a whole (missing, empty, or lacks required columns)."""


def _coerce(cell: str | None) -> Any:
    """Blank -> None; numeric text -> int/float; anything else stays text for the validator."""
    if cell is None:
        return None
    text = cell.strip()
    if text == "":
        return None
    if _INTEGER.match(text):
        return int(text)
    try:
        return float(text)
    except ValueError:
        return text


def read_csv_records(path: str | Path) -> list[dict[str, Any]]:
    """Read raw records (unvalidated). The date column is kept as stripped text."""
    file = Path(path)
    if not file.is_file():
        raise DatasetFormatError(f"dataset not found: {file}")

    with file.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        header = [name.strip() for name in (reader.fieldnames or [])]
        if not header:
            raise DatasetFormatError(f"dataset is empty: {file}")
        missing = [name for name in REQUIRED_FIELDS if name not in header]
        if missing:
            raise DatasetFormatError(f"dataset missing required columns: {', '.join(missing)}")

        records: list[dict[str, Any]] = []
        for row in reader:
            normalised = {(key or "").strip(): value for key, value in row.items()}
            if all((value or "").strip() == "" for value in normalised.values()):
                continue  # blank line
            record: dict[str, Any] = {"date": (normalised["date"] or "").strip() or None}
            record.update({name: _coerce(normalised[name]) for name in REQUIRED_FIELDS if name != "date"})
            records.append(record)
    return records


def load_clean_csv(path: str | Path) -> ValidationResult:
    return validate_records(read_csv_records(path))
