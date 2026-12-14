
from pathlib import Path
import json

import numpy as np
import pandas as pd

# ============================================================
# RF-07: RF-06 TEST ERROR ANALYSIS
#
# Diagnostic analysis only.
# Does not train, tune, or modify any model.
# Reads RF-06 test predictions and reports.
# Writes only to reports/rf07_error_analysis.
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_DIR / "reports" / "rf06_test_evaluation"
OUTPUT_DIR = PROJECT_DIR / "reports" / "rf07_error_analysis"

PREDICTIONS_PATH = INPUT_DIR / "rf06_test_predictions.csv"
CLASS_REPORT_PATH = INPUT_DIR / "rf06_test_classification_report.csv"
CONFUSION_PATH = INPUT_DIR / "rf06_test_confusion_matrix.csv"
SUMMARY_PATH = INPUT_DIR / "rf06_test_summary.json"

OUTPUT_FILES = [
    OUTPUT_DIR / "rf07_class_error_analysis.csv",
    OUTPUT_DIR / "rf07_confusion_pairs.csv",
    OUTPUT_DIR / "rf07_error_predictions.csv",
    OUTPUT_DIR / "rf07_summary.json",
]

CLASS_NAMES = [
    "barley",
    "wheat",
    "rapeseed",
    "corn",
    "permanent meadows",
    "temporary meadows",
]

# ============================================================
# SAFETY CHECKS
# ============================================================

for path in [
    PREDICTIONS_PATH,
    CLASS_REPORT_PATH,
    CONFUSION_PATH,
    SUMMARY_PATH,
]:
    if not path.exists():
        raise FileNotFoundError(f"Required input missing: {path}")

existing = [str(path) for path in OUTPUT_FILES if path.exists()]

if existing:
    raise FileExistsError(
        "RF-07 output already exists. Nothing was overwritten:\n"
        + "\n".join(existing)
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# LOAD RF-06 RESULTS
# ============================================================

print("\nLoading RF-06 test results...")

predictions = pd.read_csv(PREDICTIONS_PATH)
class_report = pd.read_csv(CLASS_REPORT_PATH, index_col=0)
confusion = pd.read_csv(CONFUSION_PATH, index_col=0)

with open(SUMMARY_PATH, "r", encoding="utf-8") as file:
    original_summary = json.load(file)

required_columns = {
    "field_id",
    "actual_class_id",
    "predicted_class_id",
    "actual_class",
    "predicted_class",
    "correct",
}

if not required_columns.issubset(predictions.columns):
    raise ValueError(
        f"Prediction file missing columns: "
        f"{required_columns - set(predictions.columns)}"
    )

if predictions["field_id"].duplicated().any():
    raise ValueError("Duplicate field IDs found in predictions.")

predictions["correct"] = (
    predictions["correct"]
    .astype(str)
    .str.lower()
    .map({"true": True, "false": False})
)

if predictions["correct"].isna().any():
    raise ValueError("Invalid values in correct column.")

calculated_correct = (
    predictions["actual_class_id"]
    == predictions["predicted_class_id"]
)

if not np.array_equal(
    predictions["correct"].to_numpy(),
    calculated_correct.to_numpy(),
):
    raise ValueError("Correct column does not match actual/predicted labels.")

if len(predictions) != int(original_summary["test_records"]):
    raise ValueError("Prediction count does not match RF-06 summary.")

print("Loaded test predictions:", len(predictions))

# ============================================================
# CLASS-WISE ERROR ANALYSIS
# ============================================================

print("\nCalculating class-wise errors...")

class_rows = []

for class_name in CLASS_NAMES:

    subset = predictions[
        predictions["actual_class"] == class_name
    ]

    total = len(subset)
    correct = int(subset["correct"].sum())
    incorrect = total - correct

    accuracy = correct / total if total else 0.0
    error_rate = incorrect / total if total else 0.0

    class_rows.append({
        "class": class_name,
        "total_fields": total,
        "correct_predictions": correct,
        "incorrect_predictions": incorrect,
        "class_accuracy": accuracy,
        "class_error_rate": error_rate,
    })

class_errors = pd.DataFrame(class_rows)

# ============================================================
# CONFUSION PAIR ANALYSIS
# ============================================================

print("Analyzing misclassification pairs...")

incorrect = predictions[
    predictions["correct"] == False
].copy()

pair_analysis = (
    incorrect.groupby(
        ["actual_class", "predicted_class"],
        dropna=False,
    )
    .size()
    .reset_index(name="error_count")
    .sort_values("error_count", ascending=False)
    .reset_index(drop=True)
)

total_errors = len(incorrect)

pair_analysis["percentage_of_all_errors"] = (
    pair_analysis["error_count"] / total_errors
    if total_errors
    else 0.0
)

# ============================================================
# SPECIFIC CONFUSION INVESTIGATION
# ============================================================

print("Investigating major crop confusions...")

major_pairs = [
    ("barley", "wheat"),
    ("wheat", "barley"),
    ("permanent meadows", "temporary meadows"),
    ("temporary meadows", "permanent meadows"),
]

major_pair_rows = []

for actual, predicted in major_pairs:

    count = len(
        predictions[
            (predictions["actual_class"] == actual)
            & (predictions["predicted_class"] == predicted)
        ]
    )

    actual_total = len(
        predictions[predictions["actual_class"] == actual]
    )

    major_pair_rows.append({
        "actual_class": actual,
        "predicted_class": predicted,
        "error_count": count,
        "percentage_of_actual_class": (
            count / actual_total if actual_total else 0.0
        ),
    })

major_pairs_df = pd.DataFrame(major_pair_rows)

# ============================================================
# SAVE INDIVIDUAL ERROR RECORDS
# ============================================================

print("Preparing incorrect prediction records...")

error_predictions = incorrect.sort_values(
    ["actual_class", "predicted_class", "field_id"]
).reset_index(drop=True)

# ============================================================
# VALIDATE CONFUSION MATRIX
# ============================================================

confusion_values = confusion.to_numpy(dtype=np.int64)

if int(confusion_values.sum()) != len(predictions):
    raise ValueError(
        "Confusion matrix total does not match prediction count."
    )

if int(np.trace(confusion_values)) != int(
    predictions["correct"].sum()
):
    raise ValueError(
        "Confusion matrix diagonal does not match correct predictions."
    )

# ============================================================
# SUMMARY
# ============================================================

summary = {
    "experiment": "RF-07 diagnostic error analysis",
    "source_experiment": "RF-06 final test evaluation",
    "test_records": int(len(predictions)),
    "correct_predictions": int(predictions["correct"].sum()),
    "incorrect_predictions": int(total_errors),
    "overall_error_rate": float(total_errors / len(predictions)),
    "original_test_accuracy": original_summary["test_accuracy"],
    "original_test_macro_f1": original_summary["test_macro_f1"],
    "original_test_weighted_f1": original_summary["test_weighted_f1"],
    "major_confusions": major_pair_rows,
    "methodology_notes": [
        "Uses existing RF-06 test predictions only.",
        "No model training or tuning was performed.",
        "No new test predictions were generated.",
        "This is diagnostic analysis, not independent validation.",
        "The test partition was previously evaluated during RF-04.",
    ],
}

# ============================================================
# SAVE OUTPUTS
# ============================================================

class_errors.to_csv(
    OUTPUT_FILES[0],
    index=False,
)

pair_analysis.to_csv(
    OUTPUT_FILES[1],
    index=False,
)

error_predictions.to_csv(
    OUTPUT_FILES[2],
    index=False,
)

with open(OUTPUT_FILES[3], "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)

# ============================================================
# COMPLETION SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("RF-07 ERROR ANALYSIS COMPLETED")
print("=" * 65)

print(f"\nTotal test fields: {len(predictions):,}")
print(f"Correct predictions: {predictions['correct'].sum():,}")
print(f"Incorrect predictions: {total_errors:,}")
print(f"Overall error rate: {total_errors / len(predictions):.2%}")

print("\nCLASS-WISE ERROR ANALYSIS")
print(class_errors.to_string(index=False))

print("\nTOP 10 CONFUSION PAIRS")
print(pair_analysis.head(10).to_string(index=False))

print("\nMAJOR CONFUSIONS")
print(major_pairs_df.to_string(index=False))

print("\nSaved files:")

for path in OUTPUT_FILES:
    print(path)

print("\nRF-06 model and reports were not modified.")
print("No training or tuning was performed.")
print("=" * 65)
