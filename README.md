# credit_card_fraud_analysis

Online Credit Card Fraud Risk Engine combining exploratory analysis (`credit_card_fraud_detection.ipynb`), a serialized Gaussian Mixture Model (GMM) anomaly-scoring pipeline (`gmm_online_fraud_pipeline.joblib`), and a FastAPI inference service (`app/`).

## Problems This Project Solves

1. **Severe Class Imbalance & Unseen Fraud Patterns**
   - In the 100,000-row sample of OpenML credit card transaction data (`45955`), fraud is heavily concentrated in online orders (`12.62%` fraud when `online_order == 1` vs `1.37%` when `online_order == 0`).
   - Instead of relying solely on supervised classification over imbalanced labels, the model trains a **Gaussian Mixture Model (`K=6`) exclusively on legitimate (`fraud == 0`) online transactions** to learn normal spending behavior and flag low-density anomalies (`-gmm.score_samples()`).

2. **Extreme Feature Skewness**
   - Transaction features (`distance_from_home`, `distance_from_last_transaction`, `ratio_to_median_purchase_price`) exhibit heavy right-skew (skewness of `42.02`, `25.63`, and `14.04` respectively).
   - Applying `np.log1p` prior to `StandardScaler` reduces skewness (`0.44`, `1.49`, `1.20`), stabilizing density estimation for the GMM.

3. **Reducing False Positives Without Missing Fraud (Customer Friction vs. Risk)**
   - A single binary threshold creates unnecessary customer friction when legitimate transactions look slightly unusual.
   - This project solves that with a **Production 3-Tier Hybrid Risk Engine** combining the `K=6` GMM anomaly score with cardholder PIN verification (`used_pin_number`, where PIN-verified transactions show only `0.24%` fraud vs `9.64%` without PIN):
     - **Tier 1 (`AUTO_APPROVE`)**: `score < 5.4947`, or `5.4947 <= score <= 8.5` with `used_pin_number == 1`
     - **Tier 2 (`STEP_UP_OTP`, max 3 attempts)**: `5.4947 <= score <= 8.5` with `used_pin_number == 0`, or `score > 8.5` with `used_pin_number == 1`
     - **Tier 3 (`HARD_BLOCK`)**: `score > 8.5` with `used_pin_number == 0`
   - On the held-out test split (`15,500` online transactions), upgrading from GMM-only (`F1 = 0.8006`) to the Hybrid Risk Engine reduced false positives from `1,146` to `951` (`-195` FP) and improved precision from `0.7539` to `0.7867` (`F1 = 0.8184`), while keeping Tier 3 hard blocks at a `96.85%` fraud rate (`1,351 / 1,395`).

4. **Real-Time & Batch Production Serving**
   - Exposes the serialized pipeline (`gmm_online_fraud_pipeline.joblib`) via a FastAPI service (`app/main.py`) with Pydantic input validation, `/health` readiness checks, single-transaction scoring (`/predict`), and vectorized batch scoring up to 1,000 transactions (`/predict/batch`), packaged with `Dockerfile` and verified by `pytest`.

## Project Structure

- `app/` — FastAPI service (`main.py`, `risk_engine.py`, `schemas.py`) implementing a 3-tier hybrid risk engine (`AUTO_APPROVE`, `STEP_UP_OTP`, `HARD_BLOCK`).
- `tests/test_api.py` — Unit and integration tests for `/health`, `/predict`, `/predict/batch`, validation, and tier routing rules.
- `credit_card_fraud_detection.ipynb` — Exploratory analysis, `log1p` transformation comparison, and GMM training/evaluation notebook.
- `data_audit.py` — Initial data audit script for OpenML dataset ID 45955.
- `run_log1p.py`, `inject_cells.py`, `inject_binary_cells.py`, `inject_gmm_cells.py` — Supporting analysis and notebook-generation scripts.
- `gmm_online_fraud_pipeline.joblib` — Serialized `StandardScaler`, `K=6` GMM, feature list, and decision thresholds.
- `Dockerfile` — Container build for serving the FastAPI app with `uvicorn`.
- `requirements.txt` & `pyproject.toml` — Python dependencies and `pytest` configuration.

## Running Locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## API Endpoints

- `GET /health` — Readiness probe returning loaded model metadata and thresholds.
- `POST /predict` — Score a single online transaction (`online_order` must be `1`).
- `POST /predict/batch` — Vectorized scoring for 1 to 1,000 online transactions.

## Running Tests

```bash
pytest
```
