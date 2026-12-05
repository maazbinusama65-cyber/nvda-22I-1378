"""Canonical hashing and authoritative-snapshot merging."""
import copy
import hashlib
import json

import pytest

from nvda.data.snapshot import (
    CanonicalizationError,
    canonical_json,
    canonical_sha256,
    merge_history,
    safe_canonical_sha256,
)
from nvda.data.validate import validate_records


def bar(date, close=123.0, **overrides):
    # close may be None/NaN to build malformed rows; derive the other prices from a sane level.
    level = close if isinstance(close, (int, float)) and close == close and abs(close) != float("inf") else 123.0
    base = {
        "date": date,
        "open": level - 1,
        "high": level + 2,
        "low": level - 2,
        "close": close,
        "volume": 1_000_000,
    }
    return {**base, **overrides}


def reference_json(bars):
    ordered = sorted(bars, key=lambda b: b["date"])
    return json.dumps(ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def test_canonical_json_matches_the_spec_reference_implementation():
    bars = [bar("2025-03-06"), bar("2025-03-05", close=120.0)]

    assert canonical_json(bars) == reference_json(bars)


def test_canonical_json_is_compact_sorted_and_utf8():
    text = canonical_json([{"volume": 1, "date": "2025-03-06", "note": "café"}])

    assert text == '[{"date":"2025-03-06","note":"café","volume":1}]'


def test_hash_is_sha256_of_the_utf8_canonical_text():
    bars = [bar("2025-03-05"), bar("2025-03-06")]

    assert canonical_sha256(bars) == hashlib.sha256(reference_json(bars).encode("utf-8")).hexdigest()


def test_hash_ignores_key_order_and_row_order():
    a = [bar("2025-03-05"), bar("2025-03-06")]
    b = [dict(reversed(list(row.items()))) for row in reversed(a)]

    assert canonical_sha256(a) == canonical_sha256(b)


def test_hash_changes_when_a_value_changes():
    assert canonical_sha256([bar("2025-03-05")]) != canonical_sha256([bar("2025-03-05", close=124.0)])


def test_duplicate_dates_keep_input_order():
    first, second = bar("2025-03-05", close=100.0), bar("2025-03-05", close=101.0)

    decoded = json.loads(canonical_json([first, second]))

    assert [row["close"] for row in decoded] == [100.0, 101.0]


def test_hash_is_lowercase_64_hex():
    digest = canonical_sha256([bar("2025-03-05")])

    assert len(digest) == 64
    assert digest == digest.lower()
    int(digest, 16)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_numbers_cannot_be_canonicalised(bad):
    bars = [bar("2025-03-05", close=bad)]

    with pytest.raises(CanonicalizationError):
        canonical_sha256(bars)
    assert safe_canonical_sha256(bars) is None


def test_safe_hash_returns_the_digest_when_possible():
    bars = [bar("2025-03-05")]

    assert safe_canonical_sha256(bars) == canonical_sha256(bars)


def test_malformed_rows_with_null_close_still_hash():
    # The hash covers the *received* snapshot, including rows we later reject.
    bars = [bar("2025-03-05"), bar("2025-03-06", close=None)]

    assert len(canonical_sha256(bars)) == 64


def test_hashing_does_not_mutate_input():
    bars = [bar("2025-03-06"), bar("2025-03-05")]
    snapshot = copy.deepcopy(bars)

    canonical_sha256(bars)

    assert bars == snapshot


# ---------------------------------------------------------------- merge_history


def clean(*bars):
    result = validate_records(list(bars))
    assert result.ok
    return result.clean


def test_snapshot_wins_for_the_dates_it_covers():
    history = clean(bar("2025-03-04", close=100.0), bar("2025-03-05", close=101.0))
    snapshot = validate_records([bar("2025-03-05", close=999.0), bar("2025-03-06", close=102.0)])

    merged = merge_history(history, snapshot)

    assert [(b["date"], b["close"]) for b in merged] == [
        ("2025-03-04", 100.0),
        ("2025-03-05", 999.0),
        ("2025-03-06", 102.0),
    ]


def test_history_is_kept_for_dates_the_snapshot_does_not_mention():
    history = clean(bar("2025-03-03"), bar("2025-03-04"))
    snapshot = validate_records([bar("2025-03-06")])

    merged = merge_history(history, snapshot)

    assert [b["date"] for b in merged] == ["2025-03-03", "2025-03-04", "2025-03-06"]


def test_a_malformed_snapshot_row_is_not_repaired_from_history():
    history = clean(bar("2025-03-05", close=101.0))
    snapshot = validate_records([bar("2025-03-05", close=None), bar("2025-03-06")])

    merged = merge_history(history, snapshot)

    assert [b["date"] for b in merged] == ["2025-03-06"]


def test_a_repaired_bar_replaces_the_earlier_value():
    first = validate_records([bar("2025-03-05", close=None)])
    history = merge_history((), first)
    repaired = validate_records([bar("2025-03-05", close=101.0), bar("2025-03-06")])

    merged = merge_history(history, repaired)

    assert [(b["date"], b["close"]) for b in merged] == [("2025-03-05", 101.0), ("2025-03-06", 123.0)]


def test_merge_does_not_mutate_its_inputs():
    history = clean(bar("2025-03-04"))
    snapshot = validate_records([bar("2025-03-05")])
    history_before = copy.deepcopy(history)
    clean_before = copy.deepcopy(snapshot.clean)

    merge_history(history, snapshot)

    assert history == history_before
    assert snapshot.clean == clean_before


def test_merge_returns_a_tuple():
    assert isinstance(merge_history((), validate_records([bar("2025-03-05")])), tuple)
