"""Inject GMM anomaly-detection pipeline cells into the notebook."""
import json

NB_PATH = "credit_card_fraud_detection.ipynb"

with open(NB_PATH, "r") as f:
    nb = json.load(f)

# ── New cells ─────────────────────────────────────────────────────────────────

md1 = {
    "cell_type": "markdown",
    "id": "gmm-section",
    "metadata": {},
    "source": [
        "## 4. Anomaly Detection — Gaussian Mixture Model (Online Orders Only)\n",
        "\n",
        "**Strategy:** Train the GMM *only* on legitimate (`fraud == 0`) online transactions so\n",
        "the model learns the \"normal\" density. Fraudulent transactions are held out for\n",
        "validation / testing — they should fall in low-density regions.\n",
        "\n",
        "| Split | fraud == 0 | fraud == 1 |\n",
        "|-------|-----------|------------|\n",
        "| Train | 60 %      | —          |\n",
        "| Val   | 20 %      | 50 %       |\n",
        "| Test  | 20 %      | 50 %       |"
    ]
}

code_filter_split = {
    "cell_type": "code",
    "execution_count": None,
    "id": "gmm-filter-split-cell",
    "metadata": {},
    "outputs": [],
    "source": [
        "from sklearn.model_selection import train_test_split\n",
        "from sklearn.preprocessing import StandardScaler\n",
        "from sklearn.mixture import GaussianMixture\n",
        "\n",
        "# ── 1. Filter online orders only ──────────────────────────────────────────────\n",
        "df_online = df[df[\"online_order\"] == 1.0].copy()\n",
        "print(f\"Online-order rows: {len(df_online):,}\")\n",
        "print(f\"  fraud=0 : {(df_online['fraud']==0).sum():,}\")\n",
        "print(f\"  fraud=1 : {(df_online['fraud']==1).sum():,}\\n\")\n",
        "\n",
        "# ── 2. Separate legitimate vs fraudulent ─────────────────────────────────────\n",
        "FEATURES = [\"distance_from_home\", \"distance_from_last_transaction\",\n",
        "            \"ratio_to_median_purchase_price\"]\n",
        "\n",
        "legit = df_online[df_online[\"fraud\"] == 0.0]\n",
        "fraud = df_online[df_online[\"fraud\"] == 1.0]\n",
        "\n",
        "# ── 3. Split fraud==0 → Train 60% / Val 20% / Test 20% ──────────────────────\n",
        "X_legit = legit[FEATURES]\n",
        "y_legit = legit[\"fraud\"]\n",
        "\n",
        "X_train, X_tmp, y_train, y_tmp = train_test_split(\n",
        "    X_legit, y_legit, test_size=0.40, random_state=42\n",
        ")\n",
        "X_val_legit, X_test_legit, y_val_legit, y_test_legit = train_test_split(\n",
        "    X_tmp, y_tmp, test_size=0.50, random_state=42\n",
        ")\n",
        "\n",
        "# ── 4. Split fraud==1 → Val 50% / Test 50% ──────────────────────────────────\n",
        "X_fraud = fraud[FEATURES]\n",
        "y_fraud = fraud[\"fraud\"]\n",
        "\n",
        "X_val_fraud, X_test_fraud, y_val_fraud, y_test_fraud = train_test_split(\n",
        "    X_fraud, y_fraud, test_size=0.50, random_state=42\n",
        ")\n",
        "\n",
        "# ── 5. Combine Val and Test sets ─────────────────────────────────────────────\n",
        "X_val  = pd.concat([X_val_legit,  X_val_fraud])\n",
        "y_val  = pd.concat([y_val_legit,  y_val_fraud])\n",
        "X_test = pd.concat([X_test_legit, X_test_fraud])\n",
        "y_test = pd.concat([y_test_legit, y_test_fraud])\n",
        "\n",
        "print(\"Split Summary\")\n",
        "print(\"─\" * 45)\n",
        "print(f\"  Train  : {len(X_train):>6,}  (fraud=0 ONLY)\")\n",
        "print(f\"  Val    : {len(X_val):>6,}  (fraud=0: {len(X_val_legit):,}  fraud=1: {len(X_val_fraud):,})\")\n",
        "print(f\"  Test   : {len(X_test):>6,}  (fraud=0: {len(X_test_legit):,}  fraud=1: {len(X_test_fraud):,})\")\n",
        "print(f\"  Total  : {len(X_train)+len(X_val)+len(X_test):>6,}\")"
    ]
}

code_scale = {
    "cell_type": "code",
    "execution_count": None,
    "id": "gmm-scale-cell",
    "metadata": {},
    "outputs": [],
    "source": [
        "# ── 6. StandardScaler — fit on Train ONLY (prevent data leakage) ─────────────\n",
        "scaler = StandardScaler()\n",
        "X_train_sc = scaler.fit_transform(X_train)\n",
        "X_val_sc   = scaler.transform(X_val)\n",
        "X_test_sc  = scaler.transform(X_test)\n",
        "\n",
        "print(\"Scaler fit on X_train, then applied to X_val and X_test.\")\n",
        "print(f\"  X_train_sc mean ≈ {X_train_sc.mean(axis=0).round(6)}\")\n",
        "print(f\"  X_train_sc std  ≈ {X_train_sc.std(axis=0).round(4)}\")"
    ]
}

md2 = {
    "cell_type": "markdown",
    "id": "gmm-bic-section",
    "metadata": {},
    "source": [
        "### 4.1 Optimal K via BIC (Bayesian Information Criterion)"
    ]
}

code_bic = {
    "cell_type": "code",
    "execution_count": None,
    "id": "gmm-bic-cell",
    "metadata": {},
    "outputs": [],
    "source": [
        "# ── 7. Fit GMM for K = 1..8 and collect BIC ──────────────────────────────────\n",
        "K_RANGE = range(1, 9)\n",
        "bic_scores = []\n",
        "\n",
        "for k in K_RANGE:\n",
        "    gmm = GaussianMixture(\n",
        "        n_components=k,\n",
        "        covariance_type=\"full\",\n",
        "        n_init=5,\n",
        "        random_state=42,\n",
        "    )\n",
        "    gmm.fit(X_train_sc)\n",
        "    bic = gmm.bic(X_train_sc)\n",
        "    bic_scores.append(bic)\n",
        "    print(f\"  K={k}  BIC = {bic:,.2f}\")\n",
        "\n",
        "optimal_k = list(K_RANGE)[np.argmin(bic_scores)]\n",
        "print(f\"\\n✅ Optimal K = {optimal_k}  (lowest BIC = {min(bic_scores):,.2f})\")\n",
        "\n",
        "# ── 8. BIC Curve ──────────────────────────────────────────────────────────────\n",
        "fig, ax = plt.subplots(figsize=(8, 4))\n",
        "ax.plot(list(K_RANGE), bic_scores, \"o-\", color=\"#2c3e50\", linewidth=2, markersize=7)\n",
        "ax.axvline(optimal_k, color=\"#e74c3c\", linestyle=\"--\", linewidth=1.5,\n",
        "           label=f\"Optimal K = {optimal_k}\")\n",
        "ax.set_xlabel(\"Number of Components (K)\", fontsize=11)\n",
        "ax.set_ylabel(\"BIC Score\", fontsize=11)\n",
        "ax.set_title(\"Gaussian Mixture Model — BIC vs K\\n(trained on fraud=0 online orders only)\",\n",
        "             fontsize=12, fontweight=\"bold\")\n",
        "ax.set_xticks(list(K_RANGE))\n",
        "ax.legend(fontsize=10)\n",
        "ax.grid(alpha=0.3)\n",
        "plt.tight_layout()\n",
        "plt.savefig(\"gmm_bic_curve.png\", dpi=150, bbox_inches=\"tight\")\n",
        "plt.show()\n",
        "print(\"Plot saved → gmm_bic_curve.png\")"
    ]
}

# Insert before the last code cell (model-cell) — find model-section
insert_id = "model-section"
insert_idx = next(i for i, c in enumerate(nb["cells"]) if c.get("id") == insert_id)

new_cells = [md1, code_filter_split, code_scale, md2, code_bic]
for offset, cell in enumerate(new_cells):
    nb["cells"].insert(insert_idx + offset, cell)

with open(NB_PATH, "w") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"Inserted {len(new_cells)} cells at index {insert_idx}. Total: {len(nb['cells'])}")
