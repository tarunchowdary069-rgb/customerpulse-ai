"""FastAPI endpoints for sentiment analysis and customer feedback."""

import hmac
import os
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from app.analytics import summarize_feedback
from app.database import append_feedback, append_feedback_batch, list_feedback
from app.model_service import SentimentServiceError, analyze_sentiment
from app.preprocessing import clean_text, parse_feedback_csv

app = FastAPI(title="CustomerPulse AI", version="1.0.0")
bearer_scheme = HTTPBearer(auto_error=False)
MAX_UPLOAD_BYTES = 5 * 1024 * 1024


class FeedbackRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10_000)


class FeedbackResponse(BaseModel):
    id: str
    created_at: str
    text: str
    sentiment: str
    confidence: float


def require_access_token(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(bearer_scheme),
    ],
) -> None:
    expected_token = os.getenv("CUSTOMERPULSE_ACCESS_TOKEN")
    if not expected_token:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CUSTOMERPULSE_ACCESS_TOKEN is not configured.",
        )
    if credentials is None or not hmac.compare_digest(
        credentials.credentials,
        expected_token,
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="A valid bearer token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _infer(text: str) -> dict[str, object]:
    try:
        result = analyze_sentiment(text)
    except SentimentServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    return {"text": text, "sentiment": result.sentiment, "confidence": result.confidence}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post(
    "/feedback",
    response_model=FeedbackResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_feedback(
    request: FeedbackRequest,
    _: Annotated[None, Depends(require_access_token)],
) -> dict[str, str]:
    try:
        text = clean_text(request.text)
        prediction = _infer(text)
        return append_feedback(prediction)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc


@app.get("/feedback", response_model=list[FeedbackResponse])
def get_feedback(
    _: Annotated[None, Depends(require_access_token)],
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
) -> list[dict[str, str]]:
    return list_feedback(limit=limit)


@app.get("/analytics")
def get_analytics(
    _: Annotated[None, Depends(require_access_token)],
) -> dict[str, object]:
    return summarize_feedback(list_feedback())


@app.post("/feedback/upload", response_model=list[FeedbackResponse])
async def upload_feedback(
    _: Annotated[None, Depends(require_access_token)],
    file: Annotated[UploadFile, File()],
) -> list[dict[str, str]]:
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="CSV uploads cannot exceed 5 MB.",
        )
    try:
        texts = parse_feedback_csv(content)
        predictions = [_infer(text) for text in texts]
        return append_feedback_batch(predictions)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
