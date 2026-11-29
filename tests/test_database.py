import csv

from app.database import append_feedback_batch, list_feedback


def test_csv_repository_appends_batches_and_returns_newest_first(tmp_path):
    data_file = tmp_path / "processed" / "feedback.csv"
    first = append_feedback_batch(
        [
            {"text": "First", "sentiment": "positive", "confidence": 0.9},
            {"text": "Second", "sentiment": "negative", "confidence": 0.8},
        ],
        data_file,
    )

    assert len(first) == 2
    assert [record["text"] for record in list_feedback(path=data_file)] == [
        "Second",
        "First",
    ]
    with data_file.open(newline="", encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == 2
