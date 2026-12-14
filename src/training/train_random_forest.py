
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import joblib
import breizhcrops as bzh

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "raw" / "breizhcrops_official"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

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

print("Total records:", len(dataset))

# --------------------------------------------------
# EXTRACT TEMPORAL FEATURES
# --------------------------------------------------

X = []
y = []
field_ids = []

print("\nExtracting satellite time-series features...")

# Retain only adequately represented crop groups
allowed_classes = ["wheat", "barley", "rapeseed", "orchards"]

for i in range(len(dataset)):
    sample = dataset[i]

    observations = sample[0].detach().cpu().numpy()
    label = int(sample[1].item())
    field_id = int(sample[2])

    # Skip empty or invalid sequences
    if observations.ndim != 2 or observations.shape[0] == 0:
        continue

    if not np.isfinite(observations).all():
        continue

    # Mean, standard deviation, minimum and maximum
    stats = np.concatenate([
        np.mean(observations, axis=0),
        np.std(observations, axis=0),
        np.min(observations, axis=0),
        np.max(observations, axis=0)
    ])

    X.append(stats)
    y.append(label)
    field_ids.append(field_id)

    if (i + 1) % 10000 == 0:
        print(f"Processed {i + 1}/{len(dataset)}")

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y)
field_ids = np.asarray(field_ids)

print("\nFeature matrix:", X.shape)
print("Labels:", y.shape)

# --------------------------------------------------
# MAP LABELS TO CLASS NAMES
# --------------------------------------------------

index = dataset.index.reset_index(drop=True)

# Use the loader's sample order and its label mapping.
# Check that the sample labels correspond to the index.
if len(index) != len(dataset):
    raise ValueError("Dataset index and sample count do not match.")

# Build label-to-name mapping from the dataset index.
label_column = "classid"
name_column = "classname"

if label_column not in index.columns:
    raise ValueError(f"Missing {label_column} in dataset index.")

label_names = (
    index[[label_column, name_column]]
    .drop_duplicates()
    .set_index(label_column)[name_column]
    .to_dict()
)

# Keep only supported classes
allowed_labels = [
    label for label, name in label_names.items()
    if str(name).lower() in allowed_classes
]

mask = np.isin(y, allowed_labels)

X = X[mask]
y = y[mask]
field_ids = field_ids[mask]

print("\nSelected class distribution:")
for label, count in zip(*np.unique(y, return_counts=True)):
    print(label_names.get(label, str(label)), count)

# --------------------------------------------------
# FIELD-LEVEL TRAIN/TEST SPLIT
# --------------------------------------------------

unique_fields = np.unique(field_ids)

train_fields, test_fields = train_test_split(
    unique_fields,
    test_size=0.2,
    random_state=42
)

train_mask = np.isin(field_ids, train_fields)
test_mask = np.isin(field_ids, test_fields)

X_train, X_test = X[train_mask], X[test_mask]
y_train, y_test = y[train_mask], y[test_mask]

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# --------------------------------------------------
# TRAIN RANDOM FOREST
# --------------------------------------------------

print("\nTraining Random Forest...")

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

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
macro_f1 = f1_score(y_test, predictions, average="macro")

target_labels = sorted(np.unique(y_test))

print("\n===== MODEL RESULTS =====")
print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))

print("\nClassification report:")
print(classification_report(
    y_test,
    predictions,
    labels=target_labels,
    target_names=[
        str(label_names.get(label, label))
        for label in target_labels
    ],
    zero_division=0
))

# --------------------------------------------------
# SAVE MODEL AND REPORT
# --------------------------------------------------

joblib.dump(
    {
        "model": model,
        "label_names": label_names,
        "feature_names": [
            f"{stat}_feature_{band}"
            for stat in ["mean", "std", "min", "max"]
            for band in range(10)
        ]
    },
    MODEL_DIR / "crop_random_forest.joblib"
)

pd.DataFrame(
    confusion_matrix(
        y_test,
        predictions,
        labels=target_labels
    ),
    index=[label_names.get(x, x) for x in target_labels],
    columns=[label_names.get(x, x) for x in target_labels]
).to_csv(REPORT_DIR / "confusion_matrix.csv")

print("\nModel saved successfully!")
print("Location:", MODEL_DIR / "crop_random_forest.joblib")
print("Confusion matrix:", REPORT_DIR / "confusion_matrix.csv")
