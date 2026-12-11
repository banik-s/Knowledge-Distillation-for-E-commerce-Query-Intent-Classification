"""FastAPI real-time inference service for distilled query intent classification."""

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.serving.predictor import IntentPredictor
from src.serving.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_dir = os.getenv("MODEL_DIR", "artifacts/models/roberta_soft_kl")
    config_path = os.getenv("CONFIG_PATH", "configs/config.yaml")
    quantize_int8 = os.getenv("QUANTIZE_INT8", "false").strip().lower() in ("1", "true", "yes")

    predictor = IntentPredictor(
        model_dir=model_dir,
        config_path=config_path,
        quantize_int8=quantize_int8,
    )
    predictor.warmup()
    app.state.predictor = predictor
    yield


app = FastAPI(
    title="E-commerce Query Intent Distillation API",
    description="Distilled RoBERTa-base student model serving real-time 5-class query intent predictions on CPU.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    predictor: IntentPredictor = request.app.state.predictor
    return HealthResponse(
        status="ok",
        model_dir=str(predictor.model_dir),
        device=str(predictor.device),
        quantized=predictor.quantized,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    predictor: IntentPredictor = request.app.state.predictor
    result = predictor.predict(payload.query)
    return PredictResponse(**result)


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(payload: BatchPredictRequest, request: Request) -> BatchPredictResponse:
    predictor: IntentPredictor = request.app.state.predictor
    predictions, total_latency_ms = predictor.predict_batch(payload.queries)
    return BatchPredictResponse(
        predictions=[PredictResponse(**p) for p in predictions],
        total_latency_ms=total_latency_ms,
    )
