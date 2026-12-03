"""Run the log1p transform + comparison plot logic (mirrors notebook cells)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.datasets import fetch_openml

# ── Config (same as notebook) ─────────────────────────────────────────────────
DATASET_ID     = 45955
SAMPLE_SIZE    = 100_000
RANDOM_STATE   = 42
TARGET_COL     = "fraud"
CONTINUOUS_COLS = [
    "distance_from_home",
    "distance_from_last_transaction",
    "ratio_to_median_purchase_price",
]

# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading dataset …")
dataset = fetch_openml(data_id=DATASET_ID, as_frame=True, parser="auto")
df = dataset.frame
if len(df) > SAMPLE_SIZE:
    df = df.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE).reset_index(drop=True)
print(f"Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns\n")

# ── Cell 2.4: log1p transform ─────────────────────────────────────────────────
log_cols = {col: f"log1p_{col}" for col in CONTINUOUS_COLS}

for original, transformed in log_cols.items():
    df[transformed] = np.log1p(df[original])

LOG_COLS = list(log_cols.values())

print(f"{'Feature':<40}  {'Skew BEFORE':>12}  {'Skew AFTER':>12}")
print("-" * 68)
for original, transformed in log_cols.items():
    before = df[original].skew()
    after  = df[transformed].skew()
    print(f"{original:<40}  {before:>12.4f}  {after:>12.4f}")

print("\nSample of log-transformed columns:")
print(df[LOG_COLS].head())

# ── Cell 2.5: comparison plot ─────────────────────────────────────────────────
FRAUD_COLOR     = "#e74c3c"
NON_FRAUD_COLOR = "#2ecc71"
ALPHA = 0.55
BINS  = 80

fraud_mask     = df[TARGET_COL] == 1.0
non_fraud_mask = df[TARGET_COL] == 0.0
n_fraud        = int(fraud_mask.sum())
n_non_fraud    = int(non_fraud_mask.sum())

n_cols = len(CONTINUOUS_COLS)
fig, axes = plt.subplots(nrows=2, ncols=n_cols, figsize=(6 * n_cols, 10))
fig.suptitle(
    "Distribution: Before vs After log1p Transformation\n"
    "(Green = Non-Fraud  |  Red = Fraud)",
    fontsize=15, fontweight="bold", y=1.01
)

for idx, (original, transformed) in enumerate(log_cols.items()):
    # ROW 0: BEFORE
    ax_b = axes[0, idx]
    ax_b.hist(df.loc[non_fraud_mask, original], bins=BINS,
              color=NON_FRAUD_COLOR, alpha=ALPHA, label="Non-Fraud", density=True)
    ax_b.hist(df.loc[fraud_mask,     original], bins=BINS,
              color=FRAUD_COLOR,     alpha=ALPHA, label="Fraud",     density=True)
    skew_b = df[original].skew()
    ax_b.set_title(f"{original}\n[BEFORE]  skew = {skew_b:.2f}", fontsize=9, fontweight="bold")
    ax_b.set_xlabel(original, fontsize=8)
    ax_b.set_ylabel("Density")
    ax_b.legend(fontsize=8)
    ax_b.annotate(
        f"Fraud = {n_fraud:,}\nNon-Fraud = {n_non_fraud:,}",
        xy=(0.97, 0.95), xycoords="axes fraction", ha="right", va="top", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.75)
    )

    # ROW 1: AFTER log1p
    ax_a = axes[1, idx]
    ax_a.hist(df.loc[non_fraud_mask, transformed], bins=BINS,
              color=NON_FRAUD_COLOR, alpha=ALPHA, label="Non-Fraud", density=True)
    ax_a.hist(df.loc[fraud_mask,     transformed], bins=BINS,
              color=FRAUD_COLOR,     alpha=ALPHA, label="Fraud",     density=True)
    skew_a = df[transformed].skew()
    ax_a.set_title(f"{original}\n[AFTER log1p]  skew = {skew_a:.2f}", fontsize=9, fontweight="bold")
    ax_a.set_xlabel(f"log1p({original})", fontsize=8)
    ax_a.set_ylabel("Density")
    ax_a.legend(fontsize=8)
    ax_a.annotate(
        f"Fraud = {n_fraud:,}\nNon-Fraud = {n_non_fraud:,}",
        xy=(0.97, 0.95), xycoords="axes fraction", ha="right", va="top", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.75)
    )

fraud_patch     = mpatches.Patch(color=FRAUD_COLOR,     alpha=0.8, label=f"Fraud  (n = {n_fraud:,})")
non_fraud_patch = mpatches.Patch(color=NON_FRAUD_COLOR, alpha=0.8, label=f"Non-Fraud  (n = {n_non_fraud:,})")
fig.legend(handles=[fraud_patch, non_fraud_patch], loc="upper right", fontsize=11, framealpha=0.9)

plt.tight_layout()
out_path = "log1p_before_after_comparison.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nPlot saved → {out_path}")
