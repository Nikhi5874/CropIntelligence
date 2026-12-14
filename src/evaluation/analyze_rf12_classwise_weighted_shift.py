
from pathlib import Path
import json

import joblib
import pandas as pd
import numpy as np

# ============================================================
# RF-12: CLASS-WISE IMPORTANCE-WEIGHTED DOMAIN SHIFT
# Read-only analysis. RF06 remains unchanged.
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models" / "rf06" / "rf06_selected_model.joblib"
SHIFT_PATH = (
    ROOT / "reports" / "rf10" /
    "rf10_classwise_distribution_shift.csv"
)

OUTPUT_DIR = ROOT / "reports" / "rf12"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "rf12_classwise_weighted_shift.csv"
OUTPUT_SUMMARY = OUTPUT_DIR / "rf12_summary.json"

print("Loading RF06 model...")
bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
features = bundle["selected_features"]

importance = pd.DataFrame({
    "feature": features,
    "rf06_importance": model.feature_importances_
})

importance["normalized_importance"] = (
    importance["rf06_importance"] /
    importance["rf06_importance"].sum()
)

print("Loading RF10 class-wise results...")
shift = pd.read_csv(SHIFT_PATH)

# Only analyze features actually selected by RF06.
data = shift.merge(
    importance,
    on="feature",
    how="inner",
    validate="many_to_one"
)

if data.empty:
    raise ValueError("No matching selected features found.")

# Verify all six classes are represented.
expected_classes = {
    "barley",
    "wheat",
    "rapeseed",
    "corn",
    "permanent meadows",
    "temporary meadows"
}

actual_classes = set(data["class_name"].unique())

if actual_classes != expected_classes:
    raise ValueError(
        f"Unexpected class coverage. Found: {actual_classes}"
    )

# Normalize distribution-shift measurements within each class.
data["normalized_smd"] = (
    data.groupby("class_name")["absolute_smd"]
    .transform(
        lambda x: x / x.max() if x.max() > 0 else 0
    )
)

data["normalized_ks"] = (
    data.groupby("class_name")["ks_statistic"]
    .transform(
        lambda x: x / x.max() if x.max() > 0 else 0
    )
)

# Importance-weighted class-specific score.
data["class_weighted_shift_score"] = (
    data["normalized_importance"] *
    (
        0.5 * data["normalized_smd"] +
        0.5 * data["normalized_ks"]
    )
)

data = data.sort_values(
    ["class_name", "class_weighted_shift_score"],
    ascending=[True, False]
).reset_index(drop=True)

data["class_rank"] = (
    data.groupby("class_name")
    .cumcount() + 1
)

# Save full results.
data.to_csv(OUTPUT_CSV, index=False)

summary = {
    "experiment": "RF-12",
    "model": "RF-06B_105_balanced",
    "selected_features": len(features),
    "classes": {},
    "method": (
        "Within-class normalized absolute SMD and KS, "
        "equally weighted and multiplied by normalized "
        "RF06 feature importance."
    )
}

print("\n" + "=" * 75)
print("RF-12 CLASS-WISE RESULTS")
print("=" * 75)

for class_name in sorted(expected_classes):
    subset = data[data["class_name"] == class_name]

    top = subset.head(10)

    summary["classes"][class_name] = {
        "top_feature": str(top.iloc[0]["feature"]),
        "top_score": float(
            top.iloc[0]["class_weighted_shift_score"]
        ),
        "top_10_features": top["feature"].tolist()
    }

    print(f"\n{class_name.upper()} — TOP 10")

    columns = [
        "class_rank",
        "feature",
        "rf06_importance",
        "standardized_mean_difference",
        "ks_statistic",
        "class_weighted_shift_score"
    ]

    print(top[columns].to_string(index=False))

with open(OUTPUT_SUMMARY, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

print("\n" + "=" * 75)
print("RF-12 COMPLETED")
print("=" * 75)

print(f"Rows analyzed: {len(data)}")
print(f"Classes analyzed: {data['class_name'].nunique()}")
print(f"Output: {OUTPUT_CSV}")
print(f"Summary: {OUTPUT_SUMMARY}")
