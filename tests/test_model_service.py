import pytest

from app import model_service
from app.model_service import SentimentServiceError, analyze_sentiment


@pytest.fixture(autouse=True)
def clear_pipeline_cache():
    model_service._get_sentiment_pipeline.cache_clear()
    yield
    model_service._get_sentiment_pipeline.cache_clear()


def test_analyze_sentiment_uses_cached_local_pipeline(monkeypatch):
    pipeline_calls = []
    inference_calls = []

    def fake_pipeline(*args, **kwargs):
        pipeline_calls.append((args, kwargs))

        def classify(text, **inference_kwargs):
            inference_calls.append((text, inference_kwargs))
            return [{"label": "Positive", "score": 0.93}]

        return classify

    monkeypatch.setattr(model_service, "pipeline", fake_pipeline)
    monkeypatch.delenv("HF_TOKEN", raising=False)

    result = analyze_sentiment("Great experience")
    repeated_result = analyze_sentiment("Also great")

    assert result.sentiment == "positive"
    assert result.confidence == 0.93
    assert isinstance(result.confidence, float)
    assert repeated_result.sentiment == "positive"
    assert len(pipeline_calls) == 1
    assert pipeline_calls[0] == (
        ("sentiment-analysis",),
        {
            "model": model_service.DEFAULT_MODEL,
            "tokenizer": model_service.DEFAULT_MODEL,
            "framework": "pt",
            "device": -1,
        },
    )
    assert inference_calls == [
        ("Great experience", {"truncation": True, "max_length": 512}),
        ("Also great", {"truncation": True, "max_length": 512}),
    ]


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("LABEL_0", "negative"),
        ("LABEL_1", "neutral"),
        ("LABEL_2", "positive"),
        ("Negative", "negative"),
        ("nEuTrAl", "neutral"),
        ("POSITIVE", "positive"),
    ],
)
def test_analyze_sentiment_normalizes_model_labels(monkeypatch, label, expected):
    monkeypatch.setattr(
        model_service,
        "pipeline",
        lambda *args, **kwargs: lambda text, **options: [{"label": label, "score": 0.7}],
    )

    result = analyze_sentiment("Some feedback")

    assert result.sentiment == expected
    assert result.confidence == 0.7
    assert 0.0 <= result.confidence <= 1.0


def test_analyze_sentiment_rejects_unknown_labels(monkeypatch):
    monkeypatch.setattr(
        model_service,
        "pipeline",
        lambda *args, **kwargs: lambda text, **options: [{"label": "LABEL_3", "score": 0.8}],
    )

    with pytest.raises(SentimentServiceError, match="unsupported"):
        analyze_sentiment("Some feedback")


def test_analyze_sentiment_rejects_invalid_confidence(monkeypatch):
    monkeypatch.setattr(
        model_service,
        "pipeline",
        lambda *args, **kwargs: lambda text, **options: [{"label": "LABEL_0", "score": 1.2}],
    )

    with pytest.raises(SentimentServiceError, match="confidence"):
        analyze_sentiment("Some feedback")
