
from pathlib import Path
import json

import breizhcrops as bzh
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


# --------------------------------------------------
# 1. Project paths and dataset
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "data" / "raw" / "breizhcrops_official"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading BreizhCrops dataset...")

dataset = bzh.BreizhCrops(
    region="frh01",
    root=str(DATA_DIR),
    year=2017,
    level="L2A",
    verbose=True,
    preload_ram=False,
)

index = pd.read_csv(dataset.indexfile)

print("Dataset records:", len(dataset))
print("Index records:", len(index))


# --------------------------------------------------
# 2. Select six classes
# --------------------------------------------------

# Original class IDs from the dataset.
CLASS_IDS = [0, 1, 2, 3, 7, 8]

class_table = (
    index[["classid", "classname"]]
    .drop_duplicates()
    .sort_values("classid")
)

class_names = {
    int(row.classid): str(row.classname)
    for row in class_table.itertuples(index=False)
}

print("\nSelected classes:")

for class_id in CLASS_IDS:
    print(class_id, "->", class_names[class_id])


# --------------------------------------------------
# 3. Extract temporal statistical features
# --------------------------------------------------

X_list = []
y_list = []
groups_list = []

print("\nExtracting features...")

for i in range(len(dataset)):

    sample, label, field_id = dataset[i]

    # Verify dataset/index alignment.
    index_row = index.iloc[i]

    dataset_field_id = int(field_id)
    index_field_id = int(index_row["id"])

    dataset_label = int(label.item())
    index_label = int(index_row["classid"])

    if dataset_field_id != index_field_id:
        raise ValueError(
            f"Field ID mismatch at record {i}: "
            f"{dataset_field_id} != {index_field_id}"
        )

    if dataset_label != index_label:
        raise ValueError(
            f"Label mismatch at record {i}: "
            f"{dataset_label} != {index_label}"
        )

    # Ignore classes outside our six-class experiment.
    if dataset_label not in CLASS_IDS:
        continue

    sequence = sample.detach().cpu().numpy()

    # 10 input features -> 40 statistical features.
    features = np.concatenate([
        np.nanmean(sequence, axis=0),
        np.nanstd(sequence, axis=0),
        np.nanmin(sequence, axis=0),
        np.nanmax(sequence, axis=0),
    ])

    features = np.nan_to_num(
        features,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    X_list.append(features)
    y_list.append(dataset_label)
    groups_list.append(dataset_field_id)

    if (i + 1) % 20000 == 0:
        print(f"Processed {i + 1}/{len(dataset)} records")


X = np.asarray(X_list, dtype=np.float32)
y = np.asarray(y_list, dtype=np.int64)
groups = np.asarray(groups_list)

print("\nFeature extraction completed.")
print("Feature matrix:", X.shape)
print("Selected records:", len(y))


# --------------------------------------------------
# 4. Check class distribution
# --------------------------------------------------

print("\nSix-class distribution:")

for class_id in CLASS_IDS:
    count = int(np.sum(y == class_id))
    print(f"{class_names[class_id]}: {count}")


# --------------------------------------------------
# 5. Grouped stratified train/test split
# --------------------------------------------------

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

train_indices, test_indices = next(
    splitter.split(X, y, groups)
)

X_train = X[train_indices]
X_test = X[test_indices]

y_train = y[train_indices]
y_test = y[test_indices]

train_groups = set(groups[train_indices])
test_groups = set(groups[test_indices])

if train_groups.intersection(test_groups):
    raise ValueError("Data leakage detected: field IDs overlap!")

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))
print("Field overlap: None")


# --------------------------------------------------
# 6. Train Random Forest
# --------------------------------------------------

print("\nTraining six-class Random Forest...")

model = RandomForestClassifier(
    n_estimators=150,
    max_depth=18,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train, y_train)

print("Training completed.")


# --------------------------------------------------
# 7. Evaluate model
# --------------------------------------------------

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

report = classification_report(
    y_test,
    predictions,
    labels=CLASS_IDS,
    target_names=[class_names[c] for c in CLASS_IDS],
    output_dict=True,
    zero_division=0,
)

report_df = pd.DataFrame(report).transpose()

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=CLASS_IDS,
)

print("\nAccuracy:", round(accuracy, 4))
print("\nClassification report:")
print(classification_report(
    y_test,
    predictions,
    labels=CLASS_IDS,
    target_names=[class_names[c] for c in CLASS_IDS],
    zero_division=0,
))


# --------------------------------------------------
# 8. Save new model and reports
# --------------------------------------------------

model_path = MODEL_DIR / "crop_random_forest_6class.joblib"

joblib.dump(model, model_path)

report_df.to_csv(
    REPORT_DIR / "classification_report_6class.csv"
)

with open(
    REPORT_DIR / "classification_report_6class.txt",
    "w",
    encoding="utf-8",
) as file:
    file.write(
        classification_report(
            y_test,
            predictions,
            labels=CLASS_IDS,
            target_names=[class_names[c] for c in CLASS_IDS],
            zero_division=0,
        )
    )

confusion_df = pd.DataFrame(
    matrix,
    index=[class_names[c] for c in CLASS_IDS],
    columns=[class_names[c] for c in CLASS_IDS],
)

confusion_df.to_csv(
    REPORT_DIR / "confusion_matrix_6class.csv"
)

metadata = {
    "experiment": "Six-class Random Forest",
    "class_ids": CLASS_IDS,
    "class_names": [class_names[c] for c in CLASS_IDS],
    "input_features": 10,
    "summary_features": 40,
    "feature_extraction": ["mean", "std", "min", "max"],
    "split": "StratifiedGroupKFold, first of five folds",
    "random_state": 42,
    "accuracy": float(accuracy),
    "train_records": int(len(y_train)),
    "test_records": int(len(y_test)),
}

with open(
    REPORT_DIR / "experiment_metadata_6class.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(metadata, file, indent=4)


print("\n================================")
print("SIX-CLASS EXPERIMENT COMPLETED")
print("================================")

print("Model:", model_path)
print("Reports:", REPORT_DIR)
print("Accuracy:", round(accuracy, 4))
