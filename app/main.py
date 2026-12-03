"""FastAPI application entrypoint for the Online Credit Card Fraud Risk Engine."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, status

from app.risk_engine import FraudRiskEngine
from app.schemas import (
    BatchPredictionResponse,
    BatchTransactionRequest,
    HealthResponse,
    RiskPredictionResponse,
    TransactionRequest,
)

logger = logging.getLogger("fraud_risk_api")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the serialized GMM pipeline once at worker startup."""
    engine = FraudRiskEngine.from_joblib()
    app.state.engine = engine
    logger.info(
        "Loaded FraudRiskEngine (K=%d, low=%.4f, high=%.4f)",
        engine.n_components,
        engine.low_threshold,
        engine.high_threshold,
    )
    yield


app = FastAPI(
    title="Online Credit Card Fraud Risk Engine",
    description=(
        "Production 3-Tier Hybrid Risk Engine powered by a K=6 Gaussian Mixture Model "
        "and cardholder PIN verification signals."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.3f}"
    return response


def _get_engine(request: Request) -> FraudRiskEngine:
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Fraud risk model is not loaded.",
        )
    return engine


@app.get("/health", response_model=HealthResponse, tags=["Operations"])
def health_check(request: Request) -> HealthResponse:
    """Readiness probe reporting loaded pipeline parameters."""
    engine = _get_engine(request)
    return HealthResponse(
        status="ok",
        model_loaded=True,
        n_components=engine.n_components,
        features=engine.features,
        low_threshold=engine.low_threshold,
        high_threshold=engine.high_threshold,
    )


@app.post("/predict", response_model=RiskPredictionResponse, tags=["Risk Scoring"])
def predict_transaction(
    payload: TransactionRequest, request: Request
) -> RiskPredictionResponse:
    """Score a single online transaction and return its 3-tier routing decision."""
    engine = _get_engine(request)
    return engine.score_one(payload)


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    tags=["Risk Scoring"],
)
def predict_batch(
    payload: BatchTransactionRequest, request: Request
) -> BatchPredictionResponse:
    """Score up to 1,000 online transactions in a single vectorized call."""
    engine = _get_engine(request)
    return engine.score_batch(payload.transactions)
