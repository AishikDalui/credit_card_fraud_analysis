"""Inject log1p transform + comparison plot cells into the notebook."""
import json

NB_PATH = "credit_card_fraud_detection.ipynb"

with open(NB_PATH, "r") as f:
    nb = json.load(f)

# ── New cell 1: log1p transform ──────────────────────────────────────────────
log_transform_md = {
    "cell_type": "markdown",
    "id": "log-transform-section",
    "metadata": {},
    "source": [
        "### 2.4 Log1p Transformation on Skewed Continuous Features"
    ]
}

log_transform_code = {
    "cell_type": "code",
    "execution_count": None,
    "id": "log-transform-cell",
    "metadata": {},
    "outputs": [],
    "source": [
        "# ── Log1p Transform ───────────────────────────────────────────────────────────\n",
        "# All 3 continuous columns have very high skewness (42, 25.6, 14)\n",
        "# np.log1p(x) = log(1 + x)  — safe for x >= 0, compresses long right tails\n",
        "\n",
        "log_cols = {col: f\"log1p_{col}\" for col in CONTINUOUS_COLS}\n",
        "\n",
        "for original, transformed in log_cols.items():\n",
        "    df[transformed] = np.log1p(df[original])\n",
        "\n",
        "LOG_COLS = list(log_cols.values())\n",
        "\n",
        "# Print skewness before vs after\n",
        "print(f\"{'Feature':<40}  {'Skew BEFORE':>12}  {'Skew AFTER':>12}\")\n",
        "print(\"-\" * 68)\n",
        "for original, transformed in log_cols.items():\n",
        "    before = df[original].skew()\n",
        "    after  = df[transformed].skew()\n",
        "    print(f\"{original:<40}  {before:>12.4f}  {after:>12.4f}\")\n",
        "\n",
        "print(\"\\nSample of log-transformed columns:\")\n",
        "print(df[LOG_COLS].head())"
    ]
}

# ── New cell 2: comparison plot ───────────────────────────────────────────────
log_plot_md = {
    "cell_type": "markdown",
    "id": "log-transform-plot-section",
    "metadata": {},
    "source": [
        "### 2.5 Distribution Comparison — Before vs After log1p (Fraud vs Non-Fraud)"
    ]
}

log_plot_code = {
    "cell_type": "code",
    "execution_count": None,
    "id": "log-transform-plot-cell",
    "metadata": {},
    "outputs": [],
    "source": [
        "import matplotlib.patches as mpatches\n",
        "\n",
        "FRAUD_COLOR     = \"#e74c3c\"   # red   — Fraud\n",
        "NON_FRAUD_COLOR = \"#2ecc71\"   # green — Non-Fraud\n",
        "ALPHA = 0.55\n",
        "BINS  = 80\n",
        "\n",
        "fraud_mask     = df[TARGET_COL] == 1.0\n",
        "non_fraud_mask = df[TARGET_COL] == 0.0\n",
        "n_fraud        = int(fraud_mask.sum())\n",
        "n_non_fraud    = int(non_fraud_mask.sum())\n",
        "\n",
        "n_cols = len(CONTINUOUS_COLS)\n",
        "fig, axes = plt.subplots(nrows=2, ncols=n_cols, figsize=(6 * n_cols, 10))\n",
        "fig.suptitle(\n",
        "    \"Distribution: Before vs After log1p Transformation\\n\"\n",
        "    \"(Green = Non-Fraud  |  Red = Fraud)\",\n",
        "    fontsize=15, fontweight=\"bold\", y=1.01\n",
        ")\n",
        "\n",
        "for idx, (original, transformed) in enumerate(log_cols.items()):\n",
        "    # ── ROW 0 : BEFORE ───────────────────────────────────────────────────────\n",
        "    ax_b = axes[0, idx]\n",
        "    ax_b.hist(df.loc[non_fraud_mask, original], bins=BINS,\n",
        "              color=NON_FRAUD_COLOR, alpha=ALPHA, label=\"Non-Fraud\", density=True)\n",
        "    ax_b.hist(df.loc[fraud_mask,     original], bins=BINS,\n",
        "              color=FRAUD_COLOR,     alpha=ALPHA, label=\"Fraud\",     density=True)\n",
        "    skew_b = df[original].skew()\n",
        "    ax_b.set_title(f\"{original}\\n[BEFORE]  skew = {skew_b:.2f}\", fontsize=9, fontweight=\"bold\")\n",
        "    ax_b.set_xlabel(original, fontsize=8)\n",
        "    ax_b.set_ylabel(\"Density\")\n",
        "    ax_b.legend(fontsize=8)\n",
        "    ax_b.annotate(\n",
        "        f\"Fraud = {n_fraud:,}\\nNon-Fraud = {n_non_fraud:,}\",\n",
        "        xy=(0.97, 0.95), xycoords=\"axes fraction\", ha=\"right\", va=\"top\", fontsize=8,\n",
        "        bbox=dict(boxstyle=\"round,pad=0.3\", fc=\"white\", alpha=0.75)\n",
        "    )\n",
        "\n",
        "    # ── ROW 1 : AFTER log1p ──────────────────────────────────────────────────\n",
        "    ax_a = axes[1, idx]\n",
        "    ax_a.hist(df.loc[non_fraud_mask, transformed], bins=BINS,\n",
        "              color=NON_FRAUD_COLOR, alpha=ALPHA, label=\"Non-Fraud\", density=True)\n",
        "    ax_a.hist(df.loc[fraud_mask,     transformed], bins=BINS,\n",
        "              color=FRAUD_COLOR,     alpha=ALPHA, label=\"Fraud\",     density=True)\n",
        "    skew_a = df[transformed].skew()\n",
        "    ax_a.set_title(f\"{original}\\n[AFTER log1p]  skew = {skew_a:.2f}\", fontsize=9, fontweight=\"bold\")\n",
        "    ax_a.set_xlabel(f\"log1p({original})\", fontsize=8)\n",
        "    ax_a.set_ylabel(\"Density\")\n",
        "    ax_a.legend(fontsize=8)\n",
        "    ax_a.annotate(\n",
        "        f\"Fraud = {n_fraud:,}\\nNon-Fraud = {n_non_fraud:,}\",\n",
        "        xy=(0.97, 0.95), xycoords=\"axes fraction\", ha=\"right\", va=\"top\", fontsize=8,\n",
        "        bbox=dict(boxstyle=\"round,pad=0.3\", fc=\"white\", alpha=0.75)\n",
        "    )\n",
        "\n",
        "# Global legend\n",
        "fraud_patch     = mpatches.Patch(color=FRAUD_COLOR,     alpha=0.8, label=f\"Fraud  (n = {n_fraud:,})\")\n",
        "non_fraud_patch = mpatches.Patch(color=NON_FRAUD_COLOR, alpha=0.8, label=f\"Non-Fraud  (n = {n_non_fraud:,})\")\n",
        "fig.legend(handles=[fraud_patch, non_fraud_patch], loc=\"upper right\", fontsize=11, framealpha=0.9)\n",
        "\n",
        "plt.tight_layout()\n",
        "plt.savefig(\"log1p_before_after_comparison.png\", dpi=150, bbox_inches=\"tight\")\n",
        "plt.show()\n",
        "print(\"Plot saved → log1p_before_after_comparison.png\")"
    ]
}

# Find insertion point: just before model-section markdown cell
insert_before_id = "model-section"
insert_idx = None
for i, cell in enumerate(nb["cells"]):
    if cell.get("id") == insert_before_id:
        insert_idx = i
        break

if insert_idx is None:
    raise RuntimeError(f"Could not find cell with id='{insert_before_id}'")

new_cells = [log_transform_md, log_transform_code, log_plot_md, log_plot_code]
for offset, cell in enumerate(new_cells):
    nb["cells"].insert(insert_idx + offset, cell)

with open(NB_PATH, "w") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"Inserted {len(new_cells)} cells before '{insert_before_id}' (index {insert_idx}).")
print(f"Notebook now has {len(nb['cells'])} cells.")
