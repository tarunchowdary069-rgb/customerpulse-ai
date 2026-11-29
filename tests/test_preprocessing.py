import pytest

from app.preprocessing import clean_text, parse_feedback_csv


def test_clean_text_collapses_whitespace():
    assert clean_text("  Great \n customer\tservice!  ") == "Great customer service!"


def test_clean_text_rejects_empty_feedback():
    with pytest.raises(ValueError, match="cannot be empty"):
        clean_text(" \n ")


def test_parse_feedback_csv_accepts_feedback_column_and_utf8_bom():
    content = "\ufefffeedback,source\n\"Very helpful, thanks\",email\n".encode("utf-8")
    assert parse_feedback_csv(content) == ["Very helpful, thanks"]


def test_parse_feedback_csv_rejects_missing_text_column():
    with pytest.raises(ValueError, match="text"):
        parse_feedback_csv(b"source\nemail\n")


def test_parse_feedback_csv_enforces_row_limit():
    with pytest.raises(ValueError, match="more than 1"):
        parse_feedback_csv(b"text\nfirst\nsecond\n", max_rows=1)
