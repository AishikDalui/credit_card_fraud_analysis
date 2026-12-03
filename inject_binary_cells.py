"""Inject binary-column fraud breakdown cells into the notebook."""
import json

NB_PATH = "credit_card_fraud_detection.ipynb"

with open(NB_PATH, "r") as f:
    nb = json.load(f)

# ── New cells ─────────────────────────────────────────────────────────────────
md_cell = {
    "cell_type": "markdown",
    "id": "binary-fraud-section",
    "metadata": {},
    "source": [
        "### 2.6 Fraud vs Non-Fraud Breakdown in Binary Columns"
    ]
}

code_cell = {
    "cell_type": "code",
    "execution_count": None,
    "id": "binary-fraud-cell",
    "metadata": {},
    "outputs": [],
    "source": [
        "BINARY_COLS = [\"repeat_retailer\", \"used_pin_number\", \"online_order\"]\n",
        "\n",
        "# ── Table ─────────────────────────────────────────────────────────────────────\n",
        "rows = []\n",
        "for col in BINARY_COLS:\n",
        "    for val in [0.0, 1.0]:\n",
        "        mask = df[col] == val\n",
        "        total = mask.sum()\n",
        "        fraud_pct     = (df.loc[mask, TARGET_COL] == 1.0).mean() * 100\n",
        "        non_fraud_pct = (df.loc[mask, TARGET_COL] == 0.0).mean() * 100\n",
        "        rows.append({\n",
        "            \"Column\": col,\n",
        "            \"Value\": int(val),\n",
        "            \"Count\": int(total),\n",
        "            \"Fraud %\": round(fraud_pct, 2),\n",
        "            \"Non-Fraud %\": round(non_fraud_pct, 2),\n",
        "        })\n",
        "\n",
        "binary_df = pd.DataFrame(rows)\n",
        "print(binary_df.to_string(index=False))\n",
        "\n",
        "# ── Grouped Bar Chart ─────────────────────────────────────────────────────────\n",
        "fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)\n",
        "bar_w = 0.35\n",
        "\n",
        "for ax, col in zip(axes, BINARY_COLS):\n",
        "    sub = binary_df[binary_df[\"Column\"] == col]\n",
        "    x = range(len(sub))\n",
        "    ax.bar([i - bar_w/2 for i in x], sub[\"Non-Fraud %\"], width=bar_w,\n",
        "           color=\"#2ecc71\", label=\"Non-Fraud %\")\n",
        "    ax.bar([i + bar_w/2 for i in x], sub[\"Fraud %\"],     width=bar_w,\n",
        "           color=\"#e74c3c\", label=\"Fraud %\")\n",
        "    ax.set_xticks(list(x))\n",
        "    ax.set_xticklabels([f\"{col}={v}\" for v in sub[\"Value\"]])\n",
        "    ax.set_title(col, fontweight=\"bold\", fontsize=10)\n",
        "    ax.set_ylabel(\"Percentage\" if ax == axes[0] else \"\")\n",
        "    # value labels\n",
        "    for bar_group, key in [(ax.containers[0], \"Non-Fraud %\"),\n",
        "                           (ax.containers[1], \"Fraud %\")]:\n",
        "        for bar in bar_group:\n",
        "            h = bar.get_height()\n",
        "            ax.text(bar.get_x() + bar.get_width()/2, h + 0.5,\n",
        "                    f\"{h:.1f}%\", ha=\"center\", va=\"bottom\", fontsize=8)\n",
        "    ax.legend(fontsize=8)\n",
        "\n",
        "fig.suptitle(\"Fraud vs Non-Fraud % by Binary Column Value\",\n",
        "             fontweight=\"bold\", fontsize=12)\n",
        "plt.tight_layout()\n",
        "plt.savefig(\"binary_fraud_breakdown.png\", dpi=150, bbox_inches=\"tight\")\n",
        "plt.show()\n",
        "print(\"Plot saved → binary_fraud_breakdown.png\")"
    ]
}

# Insert before model-section
insert_id = "model-section"
insert_idx = next(i for i, c in enumerate(nb["cells"]) if c.get("id") == insert_id)
nb["cells"].insert(insert_idx, md_cell)
nb["cells"].insert(insert_idx + 1, code_cell)

with open(NB_PATH, "w") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"Inserted 2 cells at index {insert_idx}. Total cells: {len(nb['cells'])}")
