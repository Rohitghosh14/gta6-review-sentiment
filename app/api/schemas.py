"""Pydantic request and response schemas for the Review Reader API."""

from typing import Literal
from pydantic import BaseModel, Field, field_validator

PlatformType = Literal["playstation-5", "xbox-series-x"]
ModelIdType = Literal["tfidf", "distilbert_en", "distilbert_multi"]
SentimentType = Literal["negative", "mixed", "positive"]
ModelStateType = Literal["loaded", "available", "missing"]


class PredictRequest(BaseModel):
    text: str = Field(..., description="Raw review text (1 to 5,000 non-whitespace characters).")
    platform: PlatformType = Field(default="playstation-5")
    model: ModelIdType = Field(default="distilbert_en")

    @field_validator("text")
    @classmethod
    def validate_stripped_length(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Review text must contain 1 to 5,000 non-whitespace characters.")
        if len(stripped) > 5000:
            raise ValueError("Review text must not exceed 5,000 characters after trimming.")
        return value


class Probabilities(BaseModel):
    negative: float
    mixed: float
    positive: float


class SignalContribution(BaseModel):
    term: str
    score: float


class PredictResponse(BaseModel):
    label: SentimentType
    probabilities: Probabilities
    model: ModelIdType
    latency_ms: float
    truncated: bool
    detected_language: str
    warnings: list[str]
    why: list[SignalContribution] | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    models: dict[ModelIdType, ModelStateType]


class ModelInfo(BaseModel):
    id: ModelIdType
    name: str
    description: str
    available: bool
    status: ModelStateType
    languages: str
    test_set: str
    macro_f1: float
    baseline_macro_f1: float | None = None


class ModelsResponse(BaseModel):
    models: list[ModelInfo]
