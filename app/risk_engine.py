"""Core GMM scoring and 3-Tier Hybrid Risk Engine logic."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd

from app.schemas import (
    BatchPredictionResponse,
    BatchSummary,
    RiskDecision,
    RiskPredictionResponse,
    RiskThresholds,
    TransactionRequest,
)

DEFAULT_PIPELINE_PATH = (
    Path(__file__).resolve().parent.parent / "gmm_online_fraud_pipeline.joblib"
)

RAW_TO_LOG_FEATURE_MAP = (
    ("distance_from_home", "log1p_distance_from_home"),
    ("distance_from_last_transaction", "log1p_distance_from_last_transaction"),
    ("ratio_to_median_purchase_price", "log1p_ratio_to_median_purchase_price"),
)


class FraudRiskEngine:
    """Wraps the fitted StandardScaler, K=6 GMM, and 3-tier hybrid rules."""

    def __init__(
        self,
        scaler: object,
        gmm: object,
        features: list[str],
        n_components: int,
        low_threshold: float,
        high_threshold: float,
    ) -> None:
        self.scaler = scaler
        self.gmm = gmm
        self.features = list(features)
        self.n_components = int(n_components)
        self.low_threshold = float(low_threshold)
        self.high_threshold = float(high_threshold)
        self._thresholds = RiskThresholds(
            low=self.low_threshold, high=self.high_threshold
        )

    @classmethod
    def from_joblib(cls, path: str | Path | None = None) -> "FraudRiskEngine":
        """Load the serialized scaler, GMM model, and thresholds from disk."""
        resolved = Path(
            path or os.getenv("FRAUD_PIPELINE_PATH") or DEFAULT_PIPELINE_PATH
        )
        if not resolved.exists():
            raise FileNotFoundError(
                f"Pipeline artifact not found at '{resolved}'."
            )

        artifact = joblib.load(resolved)
        required_keys = {
            "scaler",
            "gmm",
            "features",
            "n_components",
            "low_threshold",
            "high_threshold",
        }
        missing = required_keys - set(artifact.keys())
        if missing:
            raise KeyError(
                f"Pipeline artifact '{resolved}' is missing keys: {sorted(missing)}"
            )

        return cls(
            scaler=artifact["scaler"],
            gmm=artifact["gmm"],
            features=artifact["features"],
            n_components=artifact["n_components"],
            low_threshold=artifact["low_threshold"],
            high_threshold=artifact["high_threshold"],
        )

    def _prepare_features(
        self, transactions: Iterable[TransactionRequest]
    ) -> pd.DataFrame:
        """Apply np.log1p transform and align columns with the trained scaler."""
        rows = [
            {
                log_col: float(np.log1p(getattr(tx, raw_col)))
                for raw_col, log_col in RAW_TO_LOG_FEATURE_MAP
            }
            for tx in transactions
        ]
        return pd.DataFrame(rows, columns=self.features)

    def classify(
        self, score: float, used_pin_number: int
    ) -> tuple[int, RiskDecision, bool, int | None]:
        """Map an anomaly score and PIN flag to (tier, decision, is_flagged, otp)."""
        if score < self.low_threshold:
            return 1, "AUTO_APPROVE", False, None
        if score <= self.high_threshold:
            if used_pin_number == 1:
                return 1, "AUTO_APPROVE", False, None
            return 2, "STEP_UP_OTP", True, 3
        if used_pin_number == 1:
            return 2, "STEP_UP_OTP", True, 3
        return 3, "HARD_BLOCK", True, None

    def score_batch(
        self, transactions: list[TransactionRequest]
    ) -> BatchPredictionResponse:
        """Vectorized anomaly scoring and tier routing for one or more transactions."""
        feature_df = self._prepare_features(transactions)
        scaled = self.scaler.transform(feature_df)
        anomaly_scores = -self.gmm.score_samples(scaled)

        predictions: list[RiskPredictionResponse] = []
        tier_counts = {1: 0, 2: 0, 3: 0}

        for tx, raw_score in zip(transactions, anomaly_scores):
            score = float(raw_score)
            tier, decision, is_flagged, max_otp = self.classify(
                score, tx.used_pin_number
            )
            tier_counts[tier] += 1
            predictions.append(
                RiskPredictionResponse(
                    transaction_id=tx.transaction_id,
                    anomaly_score=round(score, 6),
                    tier=tier,
                    decision=decision,
                    is_flagged_fraud=is_flagged,
                    max_otp_attempts=max_otp,
                    used_pin_number=tx.used_pin_number,
                    thresholds=self._thresholds,
                )
            )

        summary = BatchSummary(
            total=len(predictions),
            tier_1_auto_approve=tier_counts[1],
            tier_2_step_up_otp=tier_counts[2],
            tier_3_hard_block=tier_counts[3],
            flagged_count=tier_counts[2] + tier_counts[3],
        )
        return BatchPredictionResponse(predictions=predictions, summary=summary)

    def score_one(self, transaction: TransactionRequest) -> RiskPredictionResponse:
        """Score a single transaction."""
        return self.score_batch([transaction]).predictions[0]
