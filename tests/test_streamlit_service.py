import pytest

from app import streamlit_service
from app.model_service import SentimentResult
from app.streamlit_service import (
    analyze_feedback,
    analyze_feedback_csv,
    get_configured_access_token,
    get_dashboard_data,
    is_valid_access_token,
)


def test_access_token_prefers_streamlit_secret():
    token = get_configured_access_token(
        {"CUSTOMERPULSE_ACCESS_TOKEN": "secret-token"},
        {"CUSTOMERPULSE_ACCESS_TOKEN": "environment-token"},
    )

    assert token == "secret-token"


def test_access_token_falls_back_to_environment():
    token = get_configured_access_token(
        {},
        {"CUSTOMERPULSE_ACCESS_TOKEN": "environment-token"},
    )

    assert token == "environment-token"
    assert is_valid_access_token("environment-token", token)
    assert not is_valid_access_token("wrong-token", token)
    assert not is_valid_access_token("environment-token", None)


def test_analyze_feedback_uses_direct_modules_and_persists(monkeypatch):
    seen = {}

    def fake_analyze(text):
        seen["text"] = text
        return SentimentResult("positive", 0.97)

    def fake_append(record):
        seen["record"] = record
        return {"id": "test-id", **record}

    monkeypatch.setattr(streamlit_service, "analyze_sentiment", fake_analyze)
    monkeypatch.setattr(streamlit_service, "append_feedback", fake_append)

    result = analyze_feedback("  Excellent   service ")

    assert seen["text"] == "Excellent service"
    assert seen["record"] == {
        "text": "Excellent service",
        "sentiment": "positive",
        "confidence": 0.97,
    }
    assert result["id"] == "test-id"


def test_analyze_feedback_csv_uses_direct_modules_and_persists(monkeypatch):
    analyzed_texts = []
    saved_records = []

    def fake_analyze(text):
        analyzed_texts.append(text)
        return SentimentResult("neutral", 0.8)

    def fake_append_batch(records):
        saved_records.extend(records)
        return [{"id": f"id-{index}", **record} for index, record in enumerate(records)]

    monkeypatch.setattr(streamlit_service, "analyze_sentiment", fake_analyze)
    monkeypatch.setattr(streamlit_service, "append_feedback_batch", fake_append_batch)

    result = analyze_feedback_csv(b"text\nGood service\nIt was fine\n")

    assert analyzed_texts == ["Good service", "It was fine"]
    assert len(result) == 2
    assert saved_records[0] == {
        "text": "Good service",
        "sentiment": "neutral",
        "confidence": 0.8,
    }


def test_analyze_feedback_csv_rejects_files_over_size_limit():
    with pytest.raises(ValueError, match="5 MB"):
        analyze_feedback_csv(b"x" * (streamlit_service.MAX_UPLOAD_BYTES + 1))


def test_dashboard_data_returns_recent_history_and_analytics(monkeypatch):
    records = [
        {
            "id": str(index),
            "created_at": "2026-01-01T00:00:00+00:00",
            "text": f"Feedback {index}",
            "sentiment": "positive",
            "confidence": "0.9",
        }
        for index in range(120)
    ]
    monkeypatch.setattr(streamlit_service, "list_feedback", lambda: records)

    recent, metrics = get_dashboard_data()

    assert len(recent) == 100
    assert recent[0]["id"] == "0"
    assert metrics["total_feedback"] == 120
    assert metrics["sentiment_counts"]["positive"] == 120
