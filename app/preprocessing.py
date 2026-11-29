"""Input validation and normalization for customer feedback."""

import csv
import io


def clean_text(text: str) -> str:
    """Trim feedback and collapse repeated whitespace."""
    if not isinstance(text, str):
        raise TypeError("Feedback text must be a string.")

    cleaned = " ".join(text.split())
    if not cleaned:
        raise ValueError("Feedback text cannot be empty.")
    return cleaned


def parse_feedback_csv(content: bytes, max_rows: int = 500) -> list[str]:
    """Read feedback text from a CSV with a `text` or `feedback` column."""
    try:
        decoded = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV must use UTF-8 encoding.") from exc

    reader = csv.DictReader(io.StringIO(decoded))
    if not reader.fieldnames:
        raise ValueError("CSV must include a header row.")

    text_column = next(
        (
            name
            for name in reader.fieldnames
            if name and name.strip().casefold() in {"text", "feedback"}
        ),
        None,
    )
    if text_column is None:
        raise ValueError("CSV must include a 'text' or 'feedback' column.")

    feedback: list[str] = []
    for row_number, row in enumerate(reader, start=2):
        raw_text = row.get(text_column)
        if raw_text is None or not raw_text.strip():
            continue
        try:
            feedback.append(clean_text(raw_text))
        except ValueError as exc:
            raise ValueError(f"Invalid feedback on CSV row {row_number}.") from exc
        if len(feedback) > max_rows:
            raise ValueError(f"CSV cannot contain more than {max_rows} feedback rows.")

    if not feedback:
        raise ValueError("CSV does not contain any non-empty feedback.")
    return feedback
