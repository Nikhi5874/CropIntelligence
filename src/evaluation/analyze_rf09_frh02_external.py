
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

# ============================================================
# RF-09: FRH02 EXTERNAL GENERALIZATION & ERROR ANALYSIS
# Uses existing RF06 FRH02 predictions.
# Does NOT retrain or modify any model.
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_DIR / "reports" / "frh02_external_evaluation"
OUTPUT_DIR = PROJECT_DIR / "reports" / "rf09"

PREDICTIONS_FILE = INPUT_DIR / "frh02_external_predictions.csv"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "barley",
    "wheat",
    "rapeseed",
    "corn",
    "permanent meadows",
    "temporary meadows",
]

CLASS_IDS = [0, 1, 2, 3, 7, 8]

# ------------------------------------------------------------
# 1. Load predictions
# ------------------------------------------------------------

print("Loading FRH02 external predictions...")

if not PREDICTIONS_FILE.exists():
    raise FileNotFoundError(PREDICTIONS_FILE)

df = pd.read_csv(PREDICTIONS_FILE)

print("Loaded records:", len(df))
print("Columns:", df.columns.tolist())

# ------------------------------------------------------------
# 2. Validate prediction columns
# ------------------------------------------------------------

required_columns = {"classid", "prediction"}

required_columns = {"actual_class_id", "predicted_class_id"}

missing = required_columns - set(df.columns)

if missing:
    raise ValueError(
        f"Missing required columns: {sorted(missing)}. "
        f"Available columns: {df.columns.tolist()}"
    )

df["classid"] = pd.to_numeric(
    df["actual_class_id"], errors="raise"
).astype(int)

df["prediction"] = pd.to_numeric(
    df["predicted_class_id"], errors="raise"
).astype(int)

if df[["classid", "prediction"]].isna().any().any():
    raise ValueError("Missing actual or predicted class IDs.")

if not set(df["classid"]).issubset(CLASS_IDS):
    raise ValueError("Unexpected actual class IDs.")

if not set(df["prediction"]).issubset(CLASS_IDS):
    raise ValueError("Unexpected predicted class IDs.")

# ------------------------------------------------------------
# 3. Overall metrics
# ------------------------------------------------------------

y_true = df["classid"]
y_pred = df["prediction"]

accuracy = float((y_true == y_pred).mean())

report = classification_report(
    y_true,
    y_pred,
    labels=CLASS_IDS,
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0,
)

report_df = pd.DataFrame(report).transpose()
report_path = OUTPUT_DIR / "rf09_classification_report.csv"

# ------------------------------------------------------------
# 4. Confusion matrix
# ------------------------------------------------------------

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=CLASS_IDS,
)

cm_df = pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES,
)

cm_path = OUTPUT_DIR / "rf09_confusion_matrix.csv"

# ------------------------------------------------------------
# 5. Class-wise error analysis
# ------------------------------------------------------------

class_rows = []

for class_id, class_name in zip(CLASS_IDS, CLASS_NAMES):
    actual = df[df["classid"] == class_id]

    total = len(actual)
    correct = int((actual["prediction"] == class_id).sum())
    incorrect = total - correct

    class_rows.append({
        "class_id": class_id,
        "class_name": class_name,
        "total_fields": total,
        "correct_predictions": correct,
        "incorrect_predictions": incorrect,
        "accuracy": correct / total if total else 0,
        "error_rate": incorrect / total if total else 0,
    })

class_errors = pd.DataFrame(class_rows)
class_error_path = OUTPUT_DIR / "rf09_class_wise_errors.csv"

# ------------------------------------------------------------
# 6. Misclassification pairs
# ------------------------------------------------------------

wrong = df[df["classid"] != df["prediction"]].copy()

pair_analysis = (
    wrong.groupby(["classid", "prediction"])
    .size()
    .reset_index(name="error_count")
    .sort_values("error_count", ascending=False)
)

pair_analysis["actual_class"] = pair_analysis["classid"].map(
    dict(zip(CLASS_IDS, CLASS_NAMES))
)

pair_analysis["predicted_class"] = pair_analysis["prediction"].map(
    dict(zip(CLASS_IDS, CLASS_NAMES))
)

pair_analysis = pair_analysis[
    [
        "actual_class",
        "predicted_class",
        "error_count",
    ]
]

pair_path = OUTPUT_DIR / "rf09_misclassification_pairs.csv"

# ------------------------------------------------------------
# 7. Save individual incorrect predictions
# ------------------------------------------------------------

wrong_path = OUTPUT_DIR / "rf09_incorrect_predictions.csv"

# ------------------------------------------------------------
# 8. Save summary
# ------------------------------------------------------------

summary = {
    "experiment": "RF-09",
    "description": "FRH02 external generalization and error analysis",
    "training_region": "frh01",
    "external_test_region": "frh02",
    "total_fields": int(len(df)),
    "correct_predictions": int((y_true == y_pred).sum()),
    "incorrect_predictions": int((y_true != y_pred).sum()),
    "accuracy": accuracy,
    "macro_f1": float(report["macro avg"]["f1-score"]),
    "weighted_f1": float(report["weighted avg"]["f1-score"]),
    "model_retrained": False,
    "original_model_modified": False,
}

summary_path = OUTPUT_DIR / "rf09_summary.json"

# ------------------------------------------------------------
# 9. Protect existing RF-09 outputs
# ------------------------------------------------------------

output_files = [
    report_path,
    cm_path,
    class_error_path,
    pair_path,
    wrong_path,
    summary_path,
]

existing = [str(p) for p in output_files if p.exists()]

if existing:
    raise FileExistsError(
        "RF-09 output files already exist. "
        "No files were overwritten:\n" + "\n".join(existing)
    )

# ------------------------------------------------------------
# 10. Save outputs
# ------------------------------------------------------------

report_df.to_csv(report_path)
cm_df.to_csv(cm_path)
class_errors.to_csv(class_error_path, index=False)
pair_analysis.to_csv(pair_path, index=False)
wrong.to_csv(wrong_path, index=False)

with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

# ------------------------------------------------------------
# 11. Display results
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("RF-09 FRH02 EXTERNAL ERROR ANALYSIS COMPLETED")
print("=" * 65)

print("Total fields:", len(df))
print("Correct:", summary["correct_predictions"])
print("Incorrect:", summary["incorrect_predictions"])
print(f"Accuracy: {accuracy:.4%}")
print(f"Macro F1: {summary['macro_f1']:.4%}")
print(f"Weighted F1: {summary['weighted_f1']:.4%}")

print("\nCLASS-WISE ERRORS")
print(class_errors.to_string(index=False))

print("\nTOP 15 MISCLASSIFICATION PAIRS")
print(pair_analysis.head(15).to_string(index=False))

print("\nSaved RF-09 reports:")
for path in output_files:
    print(path)
