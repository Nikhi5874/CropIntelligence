
from pathlib import Path

import joblib
import pandas as pd
import numpy as np

# ============================================================
# RF-11B: IMPORTANCE-WEIGHTED DOMAIN SHIFT ANALYSIS
# Read-only analysis. Does not modify RF06.
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models" / "rf06" / "rf06_selected_model.joblib"
SHIFT_PATH = ROOT / "reports" / "rf10" / "rf10_distribution_shift_summary.csv"

OUTPUT_DIR = ROOT / "reports" / "rf11b"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "rf11b_importance_weighted_shift.csv"
OUTPUT_JSON = OUTPUT_DIR / "rf11b_summary.json"

print("Loading RF06 model bundle...")
bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
features = bundle["selected_features"]

print("Loading RF10 distribution results...")
shift = pd.read_csv(SHIFT_PATH)

importance = pd.DataFrame({
    "feature": features,
    "rf06_importance": model.feature_importances_
})

# Keep only features selected by RF06.
data = importance.merge(
    shift,
    on="feature",
    how="inner",
    validate="one_to_one"
)

if len(data) != len(features):
    missing = sorted(set(features) - set(data["feature"]))
    raise ValueError(
        f"Missing RF10 shift results for selected features: {missing}"
    )

# Normalize importance so all selected features sum to 1.
importance_sum = data["rf06_importance"].sum()

if importance_sum <= 0:
    raise ValueError("Invalid RF06 feature importance values.")

data["normalized_importance"] = (
    data["rf06_importance"] / importance_sum
)

# Component scores.
data["importance_weighted_smd"] = (
    data["normalized_importance"] * data["absolute_smd"]
)

data["importance_weighted_ks"] = (
    data["normalized_importance"] * data["ks_statistic"]
)

# Combined ranking score.
# Equal weighting of normalized SMD and KS components.
smd_max = data["absolute_smd"].max()
ks_max = data["ks_statistic"].max()

data["normalized_smd"] = (
    data["absolute_smd"] / smd_max if smd_max > 0 else 0
)

data["normalized_ks"] = (
    data["ks_statistic"] / ks_max if ks_max > 0 else 0
)

data["combined_shift_score"] = (
    data["normalized_importance"]
    * (
        0.5 * data["normalized_smd"]
        + 0.5 * data["normalized_ks"]
    )
)

data = data.sort_values(
    "combined_shift_score",
    ascending=False
).reset_index(drop=True)

data.insert(0, "rank", range(1, len(data) + 1))

# Save complete ranking.
data.to_csv(OUTPUT_CSV, index=False)

summary = {
    "experiment": "RF-11B",
    "model": "RF-06B_105_balanced",
    "source_regions": ["FRH01", "FRH02"],
    "selected_feature_count": int(len(data)),
    "ranking_method": (
        "Normalized RF06 importance multiplied by the "
        "mean of normalized absolute SMD and normalized KS statistic."
    ),
    "top_20_features": data.head(20)["feature"].tolist(),
    "top_feature": str(data.iloc[0]["feature"]),
    "top_combined_shift_score": float(
        data.iloc[0]["combined_shift_score"]
    )
}

import json

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

print("\n" + "=" * 70)
print("RF-11B COMPLETED")
print("=" * 70)

print(f"Selected features analyzed: {len(data)}")

print("\nTOP 20 IMPORTANCE-WEIGHTED DOMAIN-SHIFT FEATURES")

columns = [
    "rank",
    "feature",
    "rf06_importance",
    "standardized_mean_difference",
    "ks_statistic",
    "combined_shift_score"
]

print(data[columns].head(20).to_string(index=False))

print("\nSaved:")
print(OUTPUT_CSV)
print(OUTPUT_JSON)
