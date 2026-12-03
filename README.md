# credit_card_fraud_analysis

Online Credit Card Fraud Risk Engine combining exploratory analysis (`credit_card_fraud_detection.ipynb`), a serialized Gaussian Mixture Model (GMM) anomaly-scoring pipeline (`gmm_online_fraud_pipeline.joblib`), and a FastAPI inference service (`app/`).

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
