"""Application services used directly by the Streamlit dashboard."""

import hmac
import os
from collections.abc import Mapping

from app.analytics import summarize_feedback
from app.database import append_feedback, append_feedback_batch, list_feedback
from app.model_service import SentimentResult, analyze_sentiment
from app.preprocessing import clean_text, parse_feedback_csv


MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_FEEDBACK_LENGTH = 10_000


def get_configured_access_token(
    secrets: Mapping[str, object] | None = None,
    environment: Mapping[str, str] | None = None,
) -> str | None:
    """Prefer the Streamlit secret, with an environment fallback for local use."""
    secret_values = {} if secrets is None else secrets
    secret_token = secret_values.get("CUSTOMERPULSE_ACCESS_TOKEN")
    if isinstance(secret_token, str) and secret_token:
        return secret_token

    environment_values = os.environ if environment is None else environment
    return environment_values.get("CUSTOMERPULSE_ACCESS_TOKEN") or None


def is_valid_access_token(supplied: str, configured: str | None) -> bool:
    """Compare the supplied dashboard token without revealing the configured value."""
    return bool(configured) and hmac.compare_digest(supplied, configured)


def analyze_feedback(text: str) -> dict[str, str]:
    """Clean, classify, and persist one feedback item."""
    if not isinstance(text, str):
        raise TypeError("Feedback text must be a string.")
    if len(text) > MAX_FEEDBACK_LENGTH:
        raise ValueError("Feedback text cannot exceed 10000 characters.")

    cleaned = clean_text(text)
    prediction = analyze_sentiment(cleaned)
    return append_feedback(
        {
            "text": cleaned,
            "sentiment": prediction.sentiment,
            "confidence": prediction.confidence,
        }
    )


def analyze_feedback_csv(content: bytes) -> list[dict[str, str]]:
    """Validate, classify, and persist feedback rows from an uploaded CSV."""
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("CSV uploads cannot exceed 5 MB.")

    texts = parse_feedback_csv(content)
    predictions: list[dict[str, object]] = []
    for text in texts:
        prediction: SentimentResult = analyze_sentiment(text)
        predictions.append(
            {
                "text": text,
                "sentiment": prediction.sentiment,
                "confidence": prediction.confidence,
            }
        )
    return append_feedback_batch(predictions)


def get_dashboard_data() -> tuple[list[dict[str, str]], dict[str, object]]:
    """Return recent history and aggregate metrics from the local data store."""
    records = list_feedback()
    return records[:100], summarize_feedback(records)
