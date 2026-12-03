"""Pydantic request and response schemas for the Fraud Risk API."""

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

RiskDecision = Literal["AUTO_APPROVE", "STEP_UP_OTP", "HARD_BLOCK"]


class TransactionRequest(BaseModel):
    """Raw online transaction payload for real-time fraud scoring."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "transaction_id": "tx_987654321",
                "distance_from_home": 12.4,
                "distance_from_last_transaction": 1.8,
                "ratio_to_median_purchase_price": 1.35,
                "used_pin_number": 0,
                "online_order": 1,
            }
        }
    )

    transaction_id: str | None = Field(
        default=None,
        description="Optional caller-supplied idempotency or trace identifier.",
    )
    distance_from_home: float = Field(
        ...,
        ge=0.0,
        description="Distance from cardholder home address (>= 0).",
    )
    distance_from_last_transaction: float = Field(
        ...,
        ge=0.0,
        description="Distance from previous transaction location (>= 0).",
    )
    ratio_to_median_purchase_price: float = Field(
        ...,
        ge=0.0,
        description="Ratio of transaction amount to median purchase price (>= 0).",
    )
    used_pin_number: Literal[0, 1] = Field(
        ...,
        description="Whether PIN was verified (1) or not (0).",
    )
    online_order: Literal[0, 1] = Field(
        default=1,
        description="Must be 1; this GMM pipeline is trained exclusively on online orders.",
    )

    @field_validator(
        "distance_from_home",
        "distance_from_last_transaction",
        "ratio_to_median_purchase_price",
    )
    @classmethod
    def _must_be_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Feature value must be a finite number.")
        return value

    @model_validator(mode="after")
    def _require_online_order(self) -> "TransactionRequest":
        if self.online_order != 1:
            raise ValueError(
                "This pipeline only scores online orders (online_order must be 1)."
            )
        return self


class BatchTransactionRequest(BaseModel):
    """Batch scoring payload for up to 1,000 online transactions."""

    transactions: list[TransactionRequest] = Field(..., min_length=1, max_length=1000)


class RiskThresholds(BaseModel):
    """Decision boundaries applied by the 3-Tier Hybrid Risk Engine."""

    low: float
    high: float


class RiskPredictionResponse(BaseModel):
    """Scoring output and risk tier decision for a single transaction."""

    transaction_id: str | None = None
    anomaly_score: float = Field(
        ...,
        description="Negative log-likelihood (-gmm.score_samples); higher = more anomalous.",
    )
    tier: Literal[1, 2, 3]
    decision: RiskDecision
    is_flagged_fraud: bool = Field(
        ...,
        description="True for Tier 2 (Step-Up OTP) and Tier 3 (Hard Block).",
    )
    max_otp_attempts: int | None = Field(
        default=None,
        description="Maximum OTP verification attempts (3 for Tier 2, null otherwise).",
    )
    used_pin_number: Literal[0, 1]
    thresholds: RiskThresholds


class BatchSummary(BaseModel):
    """Aggregate tier counts for a batch scoring request."""

    total: int
    tier_1_auto_approve: int
    tier_2_step_up_otp: int
    tier_3_hard_block: int
    flagged_count: int


class BatchPredictionResponse(BaseModel):
    """Batch scoring output with per-transaction decisions and tier totals."""

    predictions: list[RiskPredictionResponse]
    summary: BatchSummary


class HealthResponse(BaseModel):
    """Service readiness and loaded model artifact metadata."""

    status: str
    model_loaded: bool
    n_components: int
    features: list[str]
    low_threshold: float
    high_threshold: float
