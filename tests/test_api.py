"""Integration and unit tests for the FastAPI Fraud Risk Engine."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.risk_engine import DEFAULT_PIPELINE_PATH, FraudRiskEngine


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def engine():
    return FraudRiskEngine.from_joblib(DEFAULT_PIPELINE_PATH)


def test_health_endpoint(client: TestClient):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["n_components"] == 6
    assert data["low_threshold"] == pytest.approx(5.4947)
    assert data["high_threshold"] == pytest.approx(8.5)
    assert "X-Process-Time-Ms" in resp.headers


@pytest.mark.parametrize(
    ("score", "pin", "expected_tier", "expected_decision", "expected_flagged", "expected_otp"),
    [
        (2.50, 0, 1, "AUTO_APPROVE", False, None),
        (5.4946, 0, 1, "AUTO_APPROVE", False, None),
        (5.4947, 1, 1, "AUTO_APPROVE", False, None),
        (8.50, 1, 1, "AUTO_APPROVE", False, None),
        (5.4947, 0, 2, "STEP_UP_OTP", True, 3),
        (8.50, 0, 2, "STEP_UP_OTP", True, 3),
        (8.5001, 1, 2, "STEP_UP_OTP", True, 3),
        (8.5001, 0, 3, "HARD_BLOCK", True, None),
    ],
)
def test_tier_boundary_rules(
    engine: FraudRiskEngine,
    score: float,
    pin: int,
    expected_tier: int,
    expected_decision: str,
    expected_flagged: bool,
    expected_otp: int | None,
):
    tier, decision, flagged, otp = engine.classify(score, pin)
    assert tier == expected_tier
    assert decision == expected_decision
    assert flagged is expected_flagged
    assert otp == expected_otp


def test_predict_matches_joblib_pipeline_and_routes_tiers(client: TestClient):
    artifact = joblib.load(DEFAULT_PIPELINE_PATH)
    scaler = artifact["scaler"]
    gmm = artifact["gmm"]
    features = artifact["features"]

    # Normal low-risk transaction -> Tier 1
    normal_tx = {
        "transaction_id": "tx-low",
        "distance_from_home": 5.0,
        "distance_from_last_transaction": 1.0,
        "ratio_to_median_purchase_price": 1.0,
        "used_pin_number": 0,
        "online_order": 1,
    }
    resp_low = client.post("/predict", json=normal_tx)
    assert resp_low.status_code == 200
    body_low = resp_low.json()

    expected_df = pd.DataFrame(
        [
            {
                "log1p_distance_from_home": np.log1p(5.0),
                "log1p_distance_from_last_transaction": np.log1p(1.0),
                "log1p_ratio_to_median_purchase_price": np.log1p(1.0),
            }
        ],
        columns=features,
    )
    expected_score = float(-gmm.score_samples(scaler.transform(expected_df))[0])
    assert body_low["anomaly_score"] == pytest.approx(expected_score, abs=1e-5)
    assert body_low["tier"] == 1
    assert body_low["decision"] == "AUTO_APPROVE"
    assert body_low["is_flagged_fraud"] is False

    # Extreme anomaly with PIN=0 -> Tier 3 Hard Block
    high_risk_no_pin = {
        "transaction_id": "tx-high-nopin",
        "distance_from_home": 450.0,
        "distance_from_last_transaction": 120.0,
        "ratio_to_median_purchase_price": 14.0,
        "used_pin_number": 0,
        "online_order": 1,
    }
    resp_high = client.post("/predict", json=high_risk_no_pin)
    assert resp_high.status_code == 200
    body_high = resp_high.json()
    assert body_high["anomaly_score"] > 8.5
    assert body_high["tier"] == 3
    assert body_high["decision"] == "HARD_BLOCK"
    assert body_high["is_flagged_fraud"] is True
    assert body_high["max_otp_attempts"] is None

    # Same extreme anomaly with PIN=1 -> Tier 2 Step-Up OTP (max 3 attempts)
    high_risk_pin = {**high_risk_no_pin, "transaction_id": "tx-high-pin", "used_pin_number": 1}
    resp_otp = client.post("/predict", json=high_risk_pin)
    assert resp_otp.status_code == 200
    body_otp = resp_otp.json()
    assert body_otp["tier"] == 2
    assert body_otp["decision"] == "STEP_UP_OTP"
    assert body_otp["is_flagged_fraud"] is True
    assert body_otp["max_otp_attempts"] == 3


def test_predict_batch(client: TestClient):
    payload = {
        "transactions": [
            {
                "transaction_id": "b1",
                "distance_from_home": 5.0,
                "distance_from_last_transaction": 1.0,
                "ratio_to_median_purchase_price": 1.0,
                "used_pin_number": 0,
            },
            {
                "transaction_id": "b2",
                "distance_from_home": 450.0,
                "distance_from_last_transaction": 120.0,
                "ratio_to_median_purchase_price": 14.0,
                "used_pin_number": 1,
            },
            {
                "transaction_id": "b3",
                "distance_from_home": 450.0,
                "distance_from_last_transaction": 120.0,
                "ratio_to_median_purchase_price": 14.0,
                "used_pin_number": 0,
            },
        ]
    }
    resp = client.post("/predict/batch", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["predictions"]) == 3
    assert data["summary"] == {
        "total": 3,
        "tier_1_auto_approve": 1,
        "tier_2_step_up_otp": 1,
        "tier_3_hard_block": 1,
        "flagged_count": 2,
    }


def test_validation_rejects_offline_or_negative_transactions(client: TestClient):
    offline_tx = {
        "distance_from_home": 5.0,
        "distance_from_last_transaction": 1.0,
        "ratio_to_median_purchase_price": 1.0,
        "used_pin_number": 0,
        "online_order": 0,
    }
    assert client.post("/predict", json=offline_tx).status_code == 422

    negative_tx = {
        "distance_from_home": -1.0,
        "distance_from_last_transaction": 1.0,
        "ratio_to_median_purchase_price": 1.0,
        "used_pin_number": 0,
    }
    assert client.post("/predict", json=negative_tx).status_code == 422
