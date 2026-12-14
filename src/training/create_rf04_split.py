
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INDEX_PATH = (
    ROOT
    / "data"
    / "raw"
    / "breizhcrops_official"
    / "2017"
    / "L2A"
    / "frh01.csv"
)

OUTPUT_DIR = ROOT / "reports" / "rf04"

MANIFEST_PATH = OUTPUT_DIR / "rf04_split_manifest.csv"
METADATA_PATH = OUTPUT_DIR / "rf04_split_metadata.json"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. EXPERIMENT SETTINGS
# ============================================================

CLASS_IDS = [0, 1, 2, 3, 7, 8]

RANDOM_STATE = 42

OUTER_FOLDS = 7
INNER_FOLDS = 6


# ============================================================
# 3. PREVENT OVERWRITING
# ============================================================

if MANIFEST_PATH.exists() or METADATA_PATH.exists():
    raise FileExistsError(
        "RF-04 split output already exists.\n"
        "Existing files will not be overwritten.\n"
        "Inspect the existing files before proceeding."
    )


# ============================================================
# 4. LOAD DATASET INDEX
# ============================================================

print("\nLoading BreizhCrops index...")

if not INDEX_PATH.exists():
    raise FileNotFoundError(
        f"Dataset index not found: {INDEX_PATH}"
    )

index = pd.read_csv(INDEX_PATH)

required_columns = {"id", "classid"}

if not required_columns.issubset(index.columns):
    raise ValueError(
        f"Missing required columns: {required_columns}"
    )

index = index[
    index["classid"].isin(CLASS_IDS)
].copy()

index["field_id"] = index["id"].astype(int)
index["class_id"] = index["classid"].astype(int)

if index["field_id"].duplicated().any():
    raise RuntimeError(
        "Duplicate field IDs detected."
    )

if index["class_id"].isna().any():
    raise RuntimeError(
        "Missing class labels detected."
    )

print("Selected fields:", len(index))


# ============================================================
# 5. PREPARE GROUPED STRATIFICATION
# ============================================================

y = index["class_id"].to_numpy()

groups = index["field_id"].to_numpy()

# Only used to provide the required X argument.
X_dummy = np.zeros((len(index), 1), dtype=np.uint8)

print("\nStarting first-stage split...")


# ============================================================
# 6. FIRST STAGE: TRAINING + VALIDATION / TEST
# ============================================================

outer = StratifiedGroupKFold(
    n_splits=OUTER_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

train_val_idx, test_idx = next(
    outer.split(X_dummy, y, groups)
)

print("First-stage split completed.")

print("Training + validation fields:", len(train_val_idx))
print("Test fields:", len(test_idx))


# ============================================================
# 7. SECOND STAGE: TRAINING / VALIDATION
# ============================================================

print("\nStarting second-stage split...")

X_inner = X_dummy[train_val_idx]

y_inner = y[train_val_idx]

groups_inner = groups[train_val_idx]

inner = StratifiedGroupKFold(
    n_splits=INNER_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE + 1
)

train_local_idx, val_local_idx = next(
    inner.split(
        X_inner,
        y_inner,
        groups_inner
    )
)

train_idx = train_val_idx[train_local_idx]

val_idx = train_val_idx[val_local_idx]

print("Second-stage split completed.")


# ============================================================
# 8. CREATE THREE-WAY MANIFEST
# ============================================================

manifest = pd.concat(
    [
        pd.DataFrame({
            "field_id": groups[train_idx],
            "class_id": y[train_idx],
            "split": "train"
        }),

        pd.DataFrame({
            "field_id": groups[val_idx],
            "class_id": y[val_idx],
            "split": "validation"
        }),

        pd.DataFrame({
            "field_id": groups[test_idx],
            "class_id": y[test_idx],
            "split": "test"
        })
    ],
    ignore_index=True
)


# ============================================================
# 9. VERIFY FIELD-LEVEL SEPARATION
# ============================================================

print("\nVerifying field separation...")

split_sets = {
    name: set(
        manifest.loc[
            manifest["split"] == name,
            "field_id"
        ]
    )
    for name in ["train", "validation", "test"]
}

train_fields = split_sets["train"]
val_fields = split_sets["validation"]
test_fields = split_sets["test"]

assert len(train_fields & val_fields) == 0
assert len(train_fields & test_fields) == 0
assert len(val_fields & test_fields) == 0

assert len(manifest) == len(index)

assert manifest["field_id"].nunique() == len(index)

assert set(manifest["class_id"].unique()) == set(CLASS_IDS)

for split_name in ["train", "validation", "test"]:
    split_classes = set(
        manifest.loc[
            manifest["split"] == split_name,
            "class_id"
        ].unique()
    )

    assert split_classes == set(CLASS_IDS), (
        f"Missing classes in {split_name}"
    )

print("Field overlap: 0")
print("All six classes present in every partition.")


# ============================================================
# 10. CLASS DISTRIBUTION
# ============================================================

distribution = (
    manifest
    .groupby(["split", "class_id"])
    .size()
    .unstack(fill_value=0)
)

split_counts = (
    manifest
    .groupby("split")
    .size()
)

split_proportions = (
    split_counts / len(manifest)
)


# ============================================================
# 11. SAVE MANIFEST
# ============================================================

manifest.to_csv(
    MANIFEST_PATH,
    index=False
)


# ============================================================
# 12. SAVE EXPERIMENT METADATA
# ============================================================

metadata = {
    "experiment": "RF-04 grouped three-way split",
    "dataset": "BreizhCrops",
    "region": "frh01",
    "year": 2017,
    "level": "L2A",

    "class_ids": CLASS_IDS,

    "random_state": RANDOM_STATE,

    "split_method": "Two-stage StratifiedGroupKFold",

    "outer_folds": OUTER_FOLDS,
    "inner_folds": INNER_FOLDS,

    "total_fields": int(len(manifest)),

    "train_fields": int(len(train_fields)),
    "validation_fields": int(len(val_fields)),
    "test_fields": int(len(test_fields)),

    "train_proportion": float(split_proportions["train"]),
    "validation_proportion": float(split_proportions["validation"]),
    "test_proportion": float(split_proportions["test"]),

    "train_validation_overlap": 0,
    "train_test_overlap": 0,
    "validation_test_overlap": 0,

    "field_overlap": 0,

    "class_distribution": {
        str(split): {
            str(class_id): int(count)
            for class_id, count in row.items()
        }
        for split, row in distribution.iterrows()
    }
}

with open(
    METADATA_PATH,
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        metadata,
        file,
        indent=4
    )


# ============================================================
# 13. FINAL REPORT
# ============================================================

print("\n" + "=" * 60)
print("RF-04 SPLIT COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nPartition sizes:")
print(split_counts)

print("\nPartition proportions:")
print((split_proportions * 100).round(2).astype(str) + "%")

print("\nClass distribution:")
print(distribution)

print("\nField overlap: 0")

print("\nSaved files:")
print(MANIFEST_PATH)
print(METADATA_PATH)

print("\nRF-04 split preparation finished.")
