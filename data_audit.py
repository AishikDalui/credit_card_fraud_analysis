"""Initial data audit for OpenML credit card fraud dataset (ID 45955)."""

from __future__ import annotations

import pandas as pd
from sklearn.datasets import fetch_openml

DATASET_ID = 45955
SAMPLE_SIZE = 100_000
RANDOM_STATE = 42
TARGET_COL = "fraud"
CONTINUOUS_COLS = [
    "distance_from_home",
    "distance_from_last_transaction",
    "ratio_to_median_purchase_price",
]


def load_sample(
    data_id: int = DATASET_ID,
    sample_size: int = SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Fetch OpenML dataset as a DataFrame and return a reproducible sample."""
    dataset = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
    df = dataset.frame
    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)
    return df


def audit_structure(df: pd.DataFrame) -> None:
    """Print dataset shape, missing value counts, and duplicate row count."""
    print("=== 1. Dataset Structure & Data Quality ===")
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Duplicate rows: {df.duplicated().sum():,}")
    print("\nMissing values per column:")
    missing = df.isna().sum()
    print(missing.to_string())
    print(f"Total missing values: {missing.sum():,}\n")


def audit_class_imbalance(df: pd.DataFrame, target_col: str = TARGET_COL) -> None:
    """Print exact counts and percentages for the fraud target classes."""
    print("=== 2. Fraud Class Imbalance ===")
    counts = df[target_col].value_counts().sort_index()
    pcts = df[target_col].value_counts(normalize=True).sort_index() * 100
    summary = pd.DataFrame(
        {
            "label": ["Non-Fraud (0)" if int(k) == 0 else "Fraud (1)" for k in counts.index],
            "count": counts.values,
            "percentage": pcts.values,
        }
    )
    print(
        summary.to_string(
            index=False,
            formatters={"count": "{:,}".format, "percentage": "{:.2f}%".format},
        )
    )
    print()


def audit_continuous_features(
    df: pd.DataFrame, cols: list[str] = CONTINUOUS_COLS
) -> pd.DataFrame:
    """Compute and print min, median, 95th percentile, max, and skewness."""
    print("=== 3. Continuous Features Summary ===")
    subset = df[cols]
    summary = pd.DataFrame(
        {
            "min": subset.min(),
            "median": subset.median(),
            "p95": subset.quantile(0.95),
            "max": subset.max(),
            "skewness": subset.skew(),
        }
    )
    print(summary.round(4).to_string())
    return summary


def main() -> None:
    df = load_sample()
    audit_structure(df)
    audit_class_imbalance(df)
    audit_continuous_features(df)


if __name__ == "__main__":
    main()
