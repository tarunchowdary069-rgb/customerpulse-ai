"""Atomic CSV-backed persistence for feedback and sentiment predictions."""

import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import tempfile
import threading
from typing import Mapping
from uuid import uuid4


FIELDS = ("id", "created_at", "text", "sentiment", "confidence")
DEFAULT_DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "processed" / "feedback.csv"
_write_lock = threading.Lock()


def _data_file(path: str | Path | None = None) -> Path:
    configured = path or os.getenv("CUSTOMERPULSE_DATA_FILE")
    return Path(configured) if configured else DEFAULT_DATA_FILE


def _read_records(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def append_feedback(record: Mapping[str, object], path: str | Path | None = None) -> dict[str, str]:
    """Append one record and return its persisted representation."""
    return append_feedback_batch([record], path)[0]


def append_feedback_batch(
    records: list[Mapping[str, object]],
    path: str | Path | None = None,
) -> list[dict[str, str]]:
    """Append multiple validated records with a single atomic file replacement."""
    prepared: list[dict[str, str]] = []
    now = datetime.now(timezone.utc).isoformat()
    for record in records:
        text = record.get("text")
        sentiment = record.get("sentiment")
        confidence = record.get("confidence")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Feedback text cannot be empty.")
        if sentiment not in {"positive", "negative", "neutral"}:
            raise ValueError("Sentiment must be positive, negative, or neutral.")
        try:
            numeric_confidence = float(confidence)
        except (TypeError, ValueError) as exc:
            raise ValueError("Confidence must be a number between 0 and 1.") from exc
        if not 0 <= numeric_confidence <= 1:
            raise ValueError("Confidence must be a number between 0 and 1.")

        prepared.append(
            {
                "id": str(uuid4()),
                "created_at": now,
                "text": text.strip(),
                "sentiment": str(sentiment),
                "confidence": str(numeric_confidence),
            }
        )

    if not prepared:
        return []

    target = _data_file(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    with _write_lock:
        try:
            existing = _read_records(target)
            with tempfile.NamedTemporaryFile(
                mode="w",
                newline="",
                encoding="utf-8",
                dir=target.parent,
                delete=False,
            ) as file:
                temporary_path = file.name
                writer = csv.DictWriter(file, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(existing)
                writer.writerows(prepared)
            os.replace(temporary_path, target)
        finally:
            if temporary_path and os.path.exists(temporary_path):
                os.unlink(temporary_path)
    return prepared


def list_feedback(
    limit: int = 1000,
    path: str | Path | None = None,
) -> list[dict[str, str]]:
    """Return the newest feedback records first."""
    if limit < 1:
        raise ValueError("Limit must be greater than zero.")
    records = _read_records(_data_file(path))
    return list(reversed(records[-limit:]))
