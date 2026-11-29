import pytest

from app.analytics import summarize_feedback


def test_summarize_feedback_counts_sentiment_and_confidence():
    summary = summarize_feedback(
        [
            {"sentiment": "positive", "confidence": "0.8"},
            {"sentiment": "negative", "confidence": "0.6"},
            {"sentiment": "positive", "confidence": "1.0"},
        ]
    )

    assert summary["total_feedback"] == 3
    assert summary["sentiment_counts"] == {"positive": 2, "neutral": 0, "negative": 1}
    assert summary["average_confidence"] == pytest.approx(0.8)
