"""CSV ingestion: the README's illustrative rows plus malformed variants."""
import pytest

from nvda.data.loader import DatasetFormatError, load_clean_csv, read_csv_records

HEADER = "date,open,high,low,close,volume\n"
SPEC_ROWS = (
    "2025-03-06,120.00,124.00,119.00,123.00,210000000\n"
    "2025-03-07,123.00,126.00,122.00,125.00,230000000\n"
    "2025-03-10,125.00,126.00,120.00,121.00,250000000\n"
)


def write(tmp_path, text, encoding="utf-8"):
    path = tmp_path / "nvda.csv"
    path.write_bytes(text.encode(encoding))
    return path


def test_spec_example_rows_load_cleanly(tmp_path):
    result = load_clean_csv(write(tmp_path, HEADER + SPEC_ROWS))

    assert result.ok
    assert [b["date"] for b in result.clean] == ["2025-03-06", "2025-03-07", "2025-03-10"]
    assert result.clean[0] == {
        "date": "2025-03-06",
        "open": 120.0,
        "high": 124.0,
        "low": 119.0,
        "close": 123.0,
        "volume": 210_000_000,
    }


def test_byte_order_mark_is_tolerated(tmp_path):
    result = load_clean_csv(write(tmp_path, "﻿" + HEADER + SPEC_ROWS))

    assert result.ok
    assert len(result.clean) == 3


def test_extra_columns_and_column_order_do_not_matter(tmp_path):
    text = "volume,close,low,high,open,date,ticker\n210000000,123,119,124,120,2025-03-06,NVDA\n"

    result = load_clean_csv(write(tmp_path, text))

    assert result.ok
    assert result.clean[0]["close"] == 123.0
    assert "ticker" not in result.clean[0]


def test_missing_required_column_is_a_format_error(tmp_path):
    text = "date,open,high,low,close\n2025-03-06,1,2,0.5,1.5\n"

    with pytest.raises(DatasetFormatError, match="volume"):
        load_clean_csv(write(tmp_path, text))


def test_empty_file_is_a_format_error(tmp_path):
    with pytest.raises(DatasetFormatError):
        load_clean_csv(write(tmp_path, ""))


def test_missing_file_is_a_format_error(tmp_path):
    with pytest.raises(DatasetFormatError, match="not found"):
        load_clean_csv(tmp_path / "absent.csv")


def test_blank_cells_become_missing_fields_not_zeroes(tmp_path):
    text = HEADER + "2025-03-06,120,124,119,,210000000\n"

    result = load_clean_csv(write(tmp_path, text))

    assert result.clean == ()
    assert [i.code for i in result.issues] == ["MISSING_FIELD"]


def test_garbage_cells_are_flagged_not_crashed(tmp_path):
    text = HEADER + "2025-03-06,abc,124,119,123,210000000\n2025-03-07,123,126,122,125,230000000\n"

    result = load_clean_csv(write(tmp_path, text))

    assert [b["date"] for b in result.clean] == ["2025-03-07"]
    assert [i.code for i in result.issues] == ["NOT_NUMERIC"]


def test_nan_and_negative_volume_are_flagged(tmp_path):
    text = HEADER + "2025-03-06,120,124,119,nan,210000000\n2025-03-07,123,126,122,125,-5\n"

    result = load_clean_csv(write(tmp_path, text))

    assert result.clean == ()
    assert {i.code for i in result.issues} == {"NON_FINITE", "BAD_VOLUME"}


def test_blank_lines_are_ignored(tmp_path):
    text = HEADER + SPEC_ROWS + "\n\n"

    assert len(read_csv_records(write(tmp_path, text))) == 3


def test_decimal_volume_text_is_rejected_rather_than_rounded(tmp_path):
    text = HEADER + "2025-03-06,120,124,119,123,210000000.5\n"

    result = load_clean_csv(write(tmp_path, text))

    assert result.clean == ()
    assert [i.code for i in result.issues] == ["BAD_VOLUME"]
