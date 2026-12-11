"""Pydantic schemas for the FastAPI query intent inference service."""

from typing import Dict, List

from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    status: str
    model_dir: str
    device: str
    quantized: bool


class PredictRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500, description="E-commerce search query")

    @field_validator("query")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be blank")
        return cleaned


class PredictResponse(BaseModel):
    intent: str
    confidence: float
    probabilities: Dict[str, float]
    latency_ms: float


class BatchPredictRequest(BaseModel):
    queries: List[str] = Field(..., min_length=1, max_length=64)

    @field_validator("queries")
    @classmethod
    def validate_queries(cls, values: List[str]) -> List[str]:
        cleaned = [v.strip() for v in values]
        if any(not v for v in cleaned):
            raise ValueError("all queries in batch must be non-blank")
        return cleaned


class BatchPredictResponse(BaseModel):
    predictions: List[PredictResponse]
    total_latency_ms: float
