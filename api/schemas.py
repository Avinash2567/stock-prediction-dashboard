"""Pydantic v2 request and response schemas for Stock Intelligence API."""
from __future__ import annotations

from datetime import date
from pydantic import BaseModel, Field, field_validator


class BacktestRequest(BaseModel):
    """Parameters for thresholded long/cash strategy simulation."""

    cost_bps: float = Field(default=10.0, ge=0.0, le=500.0, allow_inf_nan=False)
    threshold: float = Field(default=0.50, ge=0.0, le=1.0, allow_inf_nan=False)
    initial_capital: float = Field(
        default=10000.0, gt=0.0, le=1_000_000_000.0, allow_inf_nan=False
    )


class BriefingRequest(BaseModel):
    """Request body for AI plain-English briefing generation."""

    period: str = Field(default="5y", min_length=1, max_length=20)

    @field_validator("period")
    @classmethod
    def _clean_period(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("period must not be blank.")
        return cleaned


class NewsRequest(BaseModel):
    """Request body for recent headline lookup and sentiment analysis."""

    limit: int = Field(default=8, ge=1, le=50)


class CompareRequest(BaseModel):
    """Request body for multi-ticker performance and correlation comparison."""

    tickers: list[str] = Field(..., min_length=2, max_length=3)
    start: str = Field(default="2022-01-01", min_length=10, max_length=10)

    @field_validator("tickers")
    @classmethod
    def _validate_tickers(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in values:
            sym = str(raw).strip().upper()
            if sym and sym not in seen:
                cleaned.append(sym)
                seen.add(sym)
        if not (2 <= len(cleaned) <= 3):
            raise ValueError("Provide 2 to 3 distinct non-empty ticker symbols.")
        return cleaned

    @field_validator("start")
    @classmethod
    def _validate_start_date(cls, value: str) -> str:
        cleaned = value.strip()
        try:
            parsed = date.fromisoformat(cleaned)
        except ValueError as exc:
            raise ValueError("start must be a valid YYYY-MM-DD date.") from exc
        return parsed.isoformat()


class RagAskRequest(BaseModel):
    """Request body for grounded Q&A over an indexed PDF filing."""

    doc_id: str = Field(..., min_length=1, max_length=128)
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=20)

    @field_validator("doc_id", "question")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class TrackResolveRequest(BaseModel):
    """Request body for resolving pending logged forecasts against recent closes."""

    period: str = Field(default="6mo", min_length=1, max_length=20)

    @field_validator("period")
    @classmethod
    def _clean_period(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("period must not be blank.")
        return cleaned


class HealthResponse(BaseModel):
    """API health and dependency status response."""

    status: str
    version: str
    db_configured: bool
    db_connected: bool
    gemini_key_env_set: bool
