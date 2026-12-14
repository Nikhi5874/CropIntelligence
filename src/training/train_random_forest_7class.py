
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import breizhcrops as bzh

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "raw" / "breizhcrops_official"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "crop_random_forest_7class.joblib"

# Seven supported classes
ALLOWED_CLASSES = {
    "barley",
    "wheat",
    "rapeseed",
    "corn",
    "orchards",
    "permanent meadows",
    "temporary meadows"
}

# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

print("Loading BreizhCrops dataset...")

dataset = bzh.BreizhCrops(
    region="frh01",
    root=str(DATA_DIR),
    year=2017,
    level="L2A",
    verbose=False,
    preload_ram=False
)

index = dataset.index.reset_index(drop=True)

if len(index) != len(dataset):
    raise ValueError("Dataset and index lengths do not match.")

required_columns = {"id", "classid", "classname"}

if not required_columns.issubset(index.columns):
    raise ValueError(
        f"Missing index columns: {required_columns - set(index.columns)}"
    )

print("Total records:", len(dataset))

label_names = (
    index[["classid", "classname"]]
    .drop_duplicates()
    .set_index("classid")["classname"]
    .to_dict()
)

allowed_labels = {
    int(label)
    for label, name in label_names.items()
    if str(name).strip().lower() in ALLOWED_CLASSES
}

print("Selected classes:")
for label in sorted(allowed_labels):
    print(label, ":", label_names[label])

# --------------------------------------------------
# EXTRACT FEATURES AND VERIFY ALL LABELS
# --------------------------------------------------

X = []
y = []
field_ids = []

print("\nExtracting features and verifying dataset alignment...")

for i in range(len(dataset)):

    sample = dataset[i]
    observations = sample[0].detach().cpu().numpy()

    sample_label = int(sample[1].item())
    sample_field_id = int(sample[2])

    index_row = index.iloc[i]

    index_label = int(index_row["classid"])
    index_field_id = int(index_row["id"])

    # Verify every sample against the official index
    if sample_label != index_label or sample_field_id != index_field_id:
        raise ValueError(
            f"Alignment error at row {i}: "
            f"sample=({sample_field_id}, {sample_label}), "
            f"index=({index_field_id}, {index_label})"
        )

    # Exclude unsupported classes
    if sample_label not in allowed_labels:
        continue

    # Validate satellite sequence
    if observations.ndim != 2 or observations.shape[0] == 0:
        continue

    if not np.isfinite(observations).all():
        continue

    # Temporal statistical features
    features = np.concatenate([
        np.mean(observations, axis=0),
        np.std(observations, axis=0),
        np.min(observations, axis=0),
        np.max(observations, axis=0)
    ])

    X.append(features)
    y.append(sample_label)
    field_ids.append(sample_field_id)

    if (i + 1) % 10000 == 0:
        print(f"Verified and processed {i + 1}/{len(dataset)}")

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y, dtype=np.int64)
field_ids = np.asarray(field_ids)

print("\nFull dataset alignment verified.")
print("Feature matrix:", X.shape)

print("\nSelected class distribution:")
for label, count in zip(*np.unique(y, return_counts=True)):
    print(label_names[label], ":", count)

# --------------------------------------------------
# STRATIFIED FIELD-LEVEL SPLIT
# --------------------------------------------------

print("\nCreating stratified field-level split...")

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=field_ids)
)

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

train_fields = set(field_ids[train_idx])
test_fields = set(field_ids[test_idx])

if train_fields.intersection(test_fields):
    raise ValueError("Field leakage detected between train and test!")

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Field overlap: 0")

# --------------------------------------------------
# TRAIN RANDOM FOREST
# --------------------------------------------------

print("\nTraining seven-class Random Forest...")

model = RandomForestClassifier(
    n_estimators=150,
    max_depth=18,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

print("\nEvaluating model...")

predictions = model.predict(X_test)

labels = sorted(allowed_labels)
target_names = [str(label_names[label]) for label in labels]

accuracy = accuracy_score(y_test, predictions)
macro_f1 = f1_score(
    y_test, predictions, labels=labels,
    average="macro", zero_division=0
)
weighted_f1 = f1_score(
    y_test, predictions, labels=labels,
    average="weighted", zero_division=0
)

print("\n========== SEVEN-CLASS RESULTS ==========")
print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))
print("Weighted F1:", round(weighted_f1, 4))

report = classification_report(
    y_test,
    predictions,
    labels=labels,
    target_names=target_names,
    zero_division=0
)

print("\nClassification report:")
print(report)

# --------------------------------------------------
# SAVE REPORTS
# --------------------------------------------------

report_dict = classification_report(
    y_test,
    predictions,
    labels=labels,
    target_names=target_names,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report_dict).transpose().to_csv(
    REPORT_DIR / "classification_report_7class.csv"
)

with open(
    REPORT_DIR / "classification_report_7class.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

pd.DataFrame(
    cm,
    index=target_names,
    columns=target_names
).to_csv(REPORT_DIR / "confusion_matrix_7class.csv")

# --------------------------------------------------
# SAVE MODEL
# --------------------------------------------------

feature_names = [
    f"{stat}_feature_{band}"
    for stat in ["mean", "std", "min", "max"]
    for band in range(10)
]

joblib.dump(
    {
        "model": model,
        "label_names": label_names,
        "feature_names": feature_names,
        "selected_labels": labels,
        "selected_classes": target_names,
        "test_macro_f1": macro_f1,
        "test_weighted_f1": weighted_f1
    },
    MODEL_PATH
)

print("\n========== TRAINING COMPLETED ==========")
print("Model:", MODEL_PATH)
print("Classification report: reports/classification_report_7class.csv")
print("Confusion matrix: reports/confusion_matrix_7class.csv")
