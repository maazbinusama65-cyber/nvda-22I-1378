"""Row- and series-level validation rules from the dataset table in the lab spec."""
import copy

import pytest

from nvda.data.validate import validate_records


def bar(**overrides):
    base = {
        "date": "2025-03-06",
        "open": 120.0,
        "high": 124.0,
        "low": 119.0,
        "close": 123.0,
        "volume": 210_000_000,
    }
    return {**base, **overrides}


def codes(result):
    return [issue.code for issue in result.issues]


def test_valid_row_passes_and_is_normalised():
    result = validate_records([bar(open=120, high=124, low=119, close=123, volume=2.1e8)])

    assert result.ok
    assert result.issues == ()
    (clean,) = result.clean
    assert clean == bar()
    assert all(isinstance(clean[k], float) for k in ("open", "high", "low", "close"))
    assert isinstance(clean["volume"], int)


def test_empty_input_is_ok_and_empty():
    result = validate_records([])

    assert result.ok
    assert result.clean == ()
    assert result.total_rows == 0


def test_zero_volume_is_permitted():
    assert validate_records([bar(volume=0)]).ok


@pytest.mark.parametrize(
    ("overrides", "expected_code"),
    [
        ({"close": None}, "MISSING_FIELD"),
        ({"volume": None}, "MISSING_FIELD"),
        ({"close": "123.0"}, "NOT_NUMERIC"),
        ({"close": True}, "NOT_NUMERIC"),
        ({"close": float("nan")}, "NON_FINITE"),
        ({"high": float("inf")}, "NON_FINITE"),
        ({"low": 0.0, "open": 0.0, "close": 0.0, "high": 0.0}, "NON_POSITIVE_PRICE"),
        ({"open": -1.0}, "NON_POSITIVE_PRICE"),
        ({"high": 122.0}, "OHLC_INCONSISTENT"),  # high below close
        ({"low": 121.0}, "OHLC_INCONSISTENT"),  # low above open
        ({"open": 130.0}, "OHLC_INCONSISTENT"),  # open outside range
        ({"close": 118.0}, "OHLC_INCONSISTENT"),  # close below low
        ({"volume": -1}, "BAD_VOLUME"),
        ({"volume": 10.5}, "BAD_VOLUME"),
        ({"volume": "100"}, "BAD_VOLUME"),
        ({"volume": float("nan")}, "BAD_VOLUME"),
        ({"date": None}, "BAD_DATE"),
        ({"date": ""}, "BAD_DATE"),
        ({"date": "2025-3-6"}, "BAD_DATE"),
        ({"date": "20250306"}, "BAD_DATE"),
        ({"date": "2025-02-30"}, "BAD_DATE"),
        ({"date": 20250306}, "BAD_DATE"),
    ],
)
def test_invalid_row_is_dropped_with_reason(overrides, expected_code):
    result = validate_records([bar(**overrides)])

    assert not result.ok
    assert result.clean == ()
    assert expected_code in codes(result)


def test_missing_key_is_reported_as_missing_field():
    record = bar()
    del record["close"]

    result = validate_records([record])

    assert codes(result) == ["MISSING_FIELD"]
    assert result.clean == ()


def test_non_mapping_record_is_rejected():
    result = validate_records(["2025-03-06,1,2,3,4,5", None])

    assert codes(result) == ["NOT_A_MAPPING", "NOT_A_MAPPING"]
    assert result.clean == ()


def test_all_problems_in_one_row_are_reported():
    result = validate_records([bar(close=None, volume=-5)])

    assert {"MISSING_FIELD", "BAD_VOLUME"} <= set(codes(result))


def test_invalid_row_does_not_discard_its_neighbours():
    rows = [bar(date="2025-03-05"), bar(date="2025-03-06", close=None), bar(date="2025-03-07")]

    result = validate_records(rows)

    assert [b["date"] for b in result.clean] == ["2025-03-05", "2025-03-07"]
    assert result.issues[0].date == "2025-03-06"
    assert result.issues[0].index == 1


def test_identical_duplicate_dates_collapse_with_a_warning():
    result = validate_records([bar(), bar()])

    assert result.ok
    assert len(result.clean) == 1
    assert [(i.code, i.severity) for i in result.issues] == [("DUPLICATE_DATE", "warning")]


def test_conflicting_duplicate_dates_are_all_dropped():
    result = validate_records([bar(close=123.0), bar(close=122.0)])

    assert not result.ok
    assert result.clean == ()
    assert [(i.code, i.severity) for i in result.issues] == [("DUPLICATE_DATE", "error")]


def test_duplicate_date_with_one_invalid_copy_drops_both():
    result = validate_records([bar(), bar(close=None)])

    assert result.clean == ()
    assert "DUPLICATE_DATE" in codes(result)


def test_out_of_order_input_is_sorted_with_a_warning():
    rows = [bar(date="2025-03-07"), bar(date="2025-03-05"), bar(date="2025-03-06")]

    result = validate_records(rows)

    assert result.ok
    assert [b["date"] for b in result.clean] == ["2025-03-05", "2025-03-06", "2025-03-07"]
    assert [(i.code, i.severity) for i in result.issues] == [("OUT_OF_ORDER", "warning")]


def test_seen_dates_include_rows_that_were_dropped():
    rows = [bar(date="2025-03-05"), bar(date="2025-03-06", close=None)]

    result = validate_records(rows)

    assert result.seen_dates == frozenset({"2025-03-05", "2025-03-06"})


def test_validation_does_not_mutate_its_input():
    rows = [bar(volume=2.1e8), bar(date="2025-03-07", close=None)]
    snapshot = copy.deepcopy(rows)

    validate_records(rows)

    assert rows == snapshot


def test_result_is_immutable_containers():
    result = validate_records([bar()])

    assert isinstance(result.clean, tuple)
    assert isinstance(result.issues, tuple)
    assert isinstance(result.seen_dates, frozenset)
    with pytest.raises(AttributeError):
        result.ok = False  # frozen dataclass; `ok` is also a property
