"""Aggregate sentiment and confidence metrics for stored feedback."""

from collections import Counter
from typing import Mapping, Sequence


def summarize_feedback(records: Sequence[Mapping[str, object]]) -> dict[str, object]:
    counts = Counter(str(record.get("sentiment", "unknown")) for record in records)
    confidences = [
        float(record["confidence"])
        for record in records
        if record.get("confidence") not in (None, "")
    ]
    return {
        "total_feedback": len(records),
        "sentiment_counts": {
            sentiment: counts.get(sentiment, 0)
            for sentiment in ("positive", "neutral", "negative")
        },
        "average_confidence": (
            sum(confidences) / len(confidences) if confidences else 0.0
        ),
    }
