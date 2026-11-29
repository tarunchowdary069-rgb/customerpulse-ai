"""Local sentiment inference with a cached Hugging Face transformer."""

from dataclasses import dataclass
from functools import lru_cache
import math

import httpx
from transformers import pipeline


DEFAULT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"


class SentimentServiceError(RuntimeError):
    """Raised when the local sentiment model cannot return a prediction."""


@dataclass(frozen=True)
class SentimentResult:
    sentiment: str
    confidence: float


@lru_cache(maxsize=1)
def _get_sentiment_pipeline():
    return pipeline(
        "sentiment-analysis",
        model=DEFAULT_MODEL,
        tokenizer=DEFAULT_MODEL,
        framework="pt",
        device=-1,
    )


def _read_result(payload: object) -> SentimentResult:
    if isinstance(payload, list) and payload and isinstance(payload[0], list):
        payload = payload[0]
    if not isinstance(payload, list) or not payload:
        raise SentimentServiceError("The sentiment model returned an empty response.")

    scores: list[tuple[str, float]] = []
    for item in payload:
        if not isinstance(item, dict):
            raise SentimentServiceError("The sentiment model returned an invalid response.")
        label = item.get("label")
        score = item.get("score")
        if not isinstance(label, str) or not isinstance(score, (int, float)):
            raise SentimentServiceError("The sentiment model returned an invalid response.")
        numeric_score = float(score)
        if not math.isfinite(numeric_score) or not 0 <= numeric_score <= 1:
            raise SentimentServiceError("The sentiment model returned an invalid confidence score.")
        scores.append((label, numeric_score))

    label, confidence = max(scores, key=lambda result: result[1])
    normalized_label = {
        "label_0": "negative",
        "label_1": "neutral",
        "label_2": "positive",
        "negative": "negative",
        "neutral": "neutral",
        "positive": "positive",
    }.get(label.casefold())
    if normalized_label is None:
        raise SentimentServiceError(
            f"The configured model returned an unsupported sentiment label: {label}."
        )
    return SentimentResult(normalized_label, confidence)


def analyze_sentiment(
    text: str,
    client: httpx.Client | None = None,
) -> SentimentResult:
    """Classify feedback with the local CPU transformer model."""
    del client  # Retained for compatibility with the former public call signature.
    try:
        prediction = _get_sentiment_pipeline()(
            text,
            truncation=True,
            max_length=512,
        )
    except SentimentServiceError:
        raise
    return _read_result(prediction)
