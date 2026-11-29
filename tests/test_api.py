from fastapi.testclient import TestClient

from app import api
from app.model_service import SentimentResult


client = TestClient(api.app)
AUTH = {"Authorization": "Bearer test-access"}


def test_health_endpoint_is_public():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_feedback_endpoint_requires_valid_access_token(monkeypatch):
    monkeypatch.setenv("CUSTOMERPULSE_ACCESS_TOKEN", "test-access")
    assert client.get("/feedback").status_code == 401
    assert client.get("/feedback", headers=AUTH).status_code == 200


def test_create_feedback_returns_and_persists_prediction(monkeypatch):
    monkeypatch.setenv("CUSTOMERPULSE_ACCESS_TOKEN", "test-access")
    monkeypatch.setattr(api, "analyze_sentiment", lambda text: SentimentResult("positive", 0.97))
    monkeypatch.setattr(
        api,
        "append_feedback",
        lambda record: {
            "id": "test-id",
            "created_at": "2026-01-01T00:00:00+00:00",
            **record,
        },
    )

    response = client.post(
        "/feedback",
        headers=AUTH,
        json={"text": "  Excellent support  "},
    )

    assert response.status_code == 201
    assert response.json()["text"] == "Excellent support"
    assert response.json()["sentiment"] == "positive"
    assert response.json()["confidence"] == 0.97


def test_upload_feedback_csv_analyzes_and_saves_batch(monkeypatch):
    monkeypatch.setenv("CUSTOMERPULSE_ACCESS_TOKEN", "test-access")
    monkeypatch.setattr(api, "analyze_sentiment", lambda text: SentimentResult("neutral", 0.8))
    monkeypatch.setattr(
        api,
        "append_feedback_batch",
        lambda records: [
            {
                "id": f"id-{index}",
                "created_at": "2026-01-01T00:00:00+00:00",
                **record,
            }
            for index, record in enumerate(records)
        ],
    )

    response = client.post(
        "/feedback/upload",
        headers=AUTH,
        files={"file": ("feedback.csv", b"text\nGood service\n", "text/csv")},
    )

    assert response.status_code == 200
    assert response.json()[0]["text"] == "Good service"
    assert response.json()[0]["sentiment"] == "neutral"


def test_upload_feedback_rejects_files_over_size_limit(monkeypatch):
    monkeypatch.setenv("CUSTOMERPULSE_ACCESS_TOKEN", "test-access")
    response = client.post(
        "/feedback/upload",
        headers=AUTH,
        files={"file": ("large.csv", b"x" * (api.MAX_UPLOAD_BYTES + 1), "text/csv")},
    )
    assert response.status_code == 413


def test_missing_access_token_configuration_fails_closed(monkeypatch):
    monkeypatch.delenv("CUSTOMERPULSE_ACCESS_TOKEN", raising=False)
    response = client.get("/feedback", headers=AUTH)
    assert response.status_code == 503
