"""FastAPI deployment service for Customer Churn Prediction."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncGenerator, Dict

from fastapi import FastAPI, HTTPException

from api.schemas import CustomerFeatures, HealthResponse, PredictionResponse
from src.predict import ChurnPredictor

predictor: ChurnPredictor | None = None


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    """Load the serialized model bundle once at startup."""
    global predictor
    models_dir = Path(os.getenv("MODELS_DIR", "models"))
    if (models_dir / "best_model.pkl").exists():
        predictor = ChurnPredictor(models_dir=models_dir)
    yield
    predictor = None


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Production-style ML service predicting telco customer churn probability and risk factors.",
    version="1.0.0",
    lifespan=lifespan,
)


def _log_prediction(payload: Dict[str, Any], result: Dict[str, Any]) -> None:
    """Optionally log prediction metadata when MongoDB URL is configured."""
    mongo_uri = os.getenv("MONGO_URI")
    if not mongo_uri:
        return
    try:
        from pymongo import MongoClient  # optional dependency for docker profile

        input_hash = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        client = MongoClient(mongo_uri, serverSelectionTimeoutMS=500)
        client["churn_db"]["predictions"].insert_one(
            {
                "input_hash": input_hash,
                "churn_probability": result["churn_probability"],
                "risk_band": result["risk_band"],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
    except Exception:
        # Do not fail inference if optional logging backend is unavailable
        pass


@app.get("/", tags=["Info"])
def root() -> Dict[str, str]:
    """Return service metadata."""
    return {
        "service": "Customer Churn Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health() -> HealthResponse:
    """Report API and model readiness."""
    return HealthResponse(
        status="ok" if predictor is not None else "model_missing",
        model_loaded=predictor is not None,
        model_name=predictor.model_name if predictor is not None else None,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(features: CustomerFeatures) -> PredictionResponse:
    """Predict churn probability, risk band, and top risk factors."""
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model bundle not loaded. Run `python src/train.py` first.",
        )
    payload = features.model_dump()
    result = predictor.predict(payload)
    _log_prediction(payload, result)
    return PredictionResponse(**result)
