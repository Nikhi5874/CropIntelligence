
from pathlib import Path
import json
import time

import h5py
import joblib
import numpy as np
import pandas as pd

import breizhcrops as bzh

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import StratifiedGroupKFold


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "data" / "raw" / "breizhcrops_official"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

H5_PATH = DATA_DIR / "2017" / "L2A" / "frh01.h5"

MODEL_PATH = MODEL_DIR / "crop_random_forest_6class_rf02.joblib"

REPORT_PATH = REPORT_DIR / "classification_report_rf02.csv"
CONFUSION_PATH = REPORT_DIR / "confusion_matrix_rf02.csv"
IMPORTANCE_PATH = REPORT_DIR / "feature_importance_rf02.csv"
METADATA_PATH = REPORT_DIR / "experiment_metadata_rf02.json"
PREDICTIONS_PATH = REPORT_DIR / "rf02_test_predictions.csv"
SPLIT_PATH = REPORT_DIR / "rf02_split_manifest.csv"

OUTPUT_FILES = [
    MODEL_PATH,
    REPORT_PATH,
    CONFUSION_PATH,
    IMPORTANCE_PATH,
    METADATA_PATH,
    PREDICTIONS_PATH,
    SPLIT_PATH
]

# Protect all existing RF-02 outputs.
existing_files = [str(p) for p in OUTPUT_FILES if p.exists()]

if existing_files:
    raise FileExistsError(
        "RF-02 output files already exist. "
        "Nothing was overwritten:\n" +
        "\n".join(existing_files)
    )


# ============================================================
# 2. EXPERIMENT CONFIGURATION
# ============================================================

REGION = "frh01"
YEAR = 2017
LEVEL = "L2A"

CLASS_IDS = [0, 1, 2, 3, 7, 8]

CLASS_NAMES = {
    0: "barley",
    1: "wheat",
    2: "rapeseed",
    3: "corn",
    7: "permanent meadows",
    8: "temporary meadows"
}

BANDS = [
    "B2", "B3", "B4", "B5", "B6",
    "B7", "B8", "B8A", "B11", "B12"
]

# HDF5 layout:
# Column 0: acquisition timestamp
# Columns 1-10: Sentinel-2 spectral bands
# Columns 11-13: CLD, EDG, SAT

RANDOM_STATE = 42

N_ESTIMATORS = 150
MAX_DEPTH = 18
MIN_SAMPLES_LEAF = 2

SEASONS = {
    "winter": [12, 1, 2],
    "spring": [3, 4, 5],
    "summer": [6, 7, 8],
    "autumn": [9, 10, 11]
}


# ============================================================
# 3. VEGETATION INDEX CALCULATION
# ============================================================

def safe_ratio(numerator, denominator):

    result = np.full(
        numerator.shape,
        np.nan,
        dtype=np.float64
    )

    np.divide(
        numerator,
        denominator,
        out=result,
        where=np.abs(denominator) > 1e-8
    )

    return result


def calculate_indices(spectra):
    """
    Band positions within the 10-band spectral matrix:

    B2  = 0
    B3  = 1
    B4  = 2
    B5  = 3
    B6  = 4
    B7  = 5
    B8  = 6
    B8A = 7
    B11 = 8
    B12 = 9
    """

    blue = spectra[:, 0]
    red = spectra[:, 2]
    red_edge = spectra[:, 3]
    nir = spectra[:, 6]
    nir_narrow = spectra[:, 7]
    swir1 = spectra[:, 8]

    ndvi = safe_ratio(
        nir - red,
        nir + red
    )

    ndmi = safe_ratio(
        nir - swir1,
        nir + swir1
    )

    ndre = safe_ratio(
        nir_narrow - red_edge,
        nir_narrow + red_edge
    )

    return {
        "NDVI": ndvi,
        "NDMI": ndmi,
        "NDRE": ndre
    }


# ============================================================
# 4. TEMPORAL FEATURE EXTRACTION
# ============================================================

def calculate_slope(days, values):
    """
    Calculate a linear trend slope without np.polyfit.
    """

    valid = np.isfinite(values)

    x = days[valid]
    y = values[valid]

    if len(x) < 2:
        return 0.0

    x_centered = x - np.mean(x)
    y_centered = y - np.mean(y)

    denominator = np.sum(x_centered ** 2)

    if denominator == 0:
        return 0.0

    return float(
        np.sum(x_centered * y_centered) / denominator
    )


def extract_features(raw):
    """
    Extract features from original HDF5 observations.

    Unlike the BreizhCrops default transform, this function
    does not randomly reduce the sequence to 45 observations.
    """

    if raw.ndim != 2 or raw.shape[1] != 14:
        raise ValueError(
            f"Unexpected HDF5 shape: {raw.shape}"
        )

    # Remove rows with invalid values.
    valid_mask = np.isfinite(raw).all(axis=1)
    raw = raw[valid_mask]

    if len(raw) < 2:
        raise ValueError(
            "Insufficient valid observations."
        )

    # Extract original acquisition dates.
    timestamps = raw[:, 0].astype(np.int64)

    dates = pd.to_datetime(
        timestamps,
        unit="ns",
        errors="coerce"
    )

    date_valid = ~dates.isna()

    raw = raw[date_valid]
    dates = dates[date_valid]

    if len(dates) < 2:
        raise ValueError(
            "Insufficient valid acquisition dates."
        )

    # Sort by acquisition date.
    order = np.argsort(dates.asi8, kind="stable")

    dates = dates[order]
    raw = raw[order]

    # Extract 10 spectral bands and scale reflectance.
    spectra = raw[:, 1:11].astype(np.float64) * 1e-4

    # Avoid propagating invalid spectral values.
    if not np.isfinite(spectra).all():
        raise ValueError(
            "Invalid spectral values after filtering."
        )

    features = {}
    feature_names = []

    # --------------------------------------------------------
    # A. Global spectral statistics: 40 features
    # --------------------------------------------------------

    statistics = {
        "mean": np.mean(spectra, axis=0),
        "std": np.std(spectra, axis=0),
        "min": np.min(spectra, axis=0),
        "max": np.max(spectra, axis=0)
    }

    for stat_name, values in statistics.items():

        for band_idx, band in enumerate(BANDS):

            name = f"{band}_{stat_name}"

            features[name] = float(values[band_idx])
            feature_names.append(name)

    # --------------------------------------------------------
    # B. Seasonal spectral means: 40 features
    # --------------------------------------------------------

    months = dates.month.to_numpy()

    global_band_mean = np.mean(spectra, axis=0)

    for season_name, season_months in SEASONS.items():

        season_mask = np.isin(
            months,
            season_months
        )

        if season_mask.any():
            season_mean = np.mean(
                spectra[season_mask],
                axis=0
            )
        else:
            # Fixed-size feature vector for missing seasons.
            season_mean = global_band_mean

        for band_idx, band in enumerate(BANDS):

            name = f"{season_name}_{band}_mean"

            features[name] = float(
                season_mean[band_idx]
            )

            feature_names.append(name)

    # --------------------------------------------------------
    # C. Vegetation index statistics: 12 features
    # --------------------------------------------------------

    indices = calculate_indices(spectra)

    for index_name, values in indices.items():

        valid_values = values[np.isfinite(values)]

        if len(valid_values) == 0:
            valid_values = np.array([0.0])

        index_stats = {
            "mean": np.mean(valid_values),
            "std": np.std(valid_values),
            "min": np.min(valid_values),
            "max": np.max(valid_values)
        }

        for stat_name, value in index_stats.items():

            name = f"{index_name}_{stat_name}"

            features[name] = float(value)
            feature_names.append(name)

    # --------------------------------------------------------
    # D. Temporal trends: 3 features
    # --------------------------------------------------------

    days = dates.dayofyear.to_numpy().astype(np.float64)

    for index_name, values in indices.items():

        name = f"{index_name}_slope_per_day"

        features[name] = calculate_slope(
            days,
            values
        )

        feature_names.append(name)

    # --------------------------------------------------------
    # E. Peak NDVI timing: 1 feature
    # --------------------------------------------------------

    ndvi = indices["NDVI"]
    valid_ndvi = np.isfinite(ndvi)

    if valid_ndvi.any():

        valid_positions = np.where(valid_ndvi)[0]

        peak_position = valid_positions[
            np.argmax(ndvi[valid_ndvi])
        ]

        peak_day = float(days[peak_position])

    else:
        peak_day = 0.0

    features["NDVI_peak_day_of_year"] = peak_day
    feature_names.append("NDVI_peak_day_of_year")

    # --------------------------------------------------------
    # F. Observation and coverage features: 3 features
    # --------------------------------------------------------

    observation_count = len(dates)

    date_span = float(
        (dates[-1] - dates[0]).days
    )

    if observation_count > 1:
        average_gap = date_span / (observation_count - 1)
    else:
        average_gap = 0.0

    features["observation_count"] = float(
        observation_count
    )

    features["date_span_days"] = date_span

    features["average_observation_gap_days"] = float(
        average_gap
    )

    feature_names.extend([
        "observation_count",
        "date_span_days",
        "average_observation_gap_days"
    ])

    feature_vector = np.array(
        [features[name] for name in feature_names],
        dtype=np.float32
    )

    if not np.isfinite(feature_vector).all():
        raise ValueError(
            "Feature vector contains invalid values."
        )

    return feature_vector, feature_names


# ============================================================
# 5. LOAD BREIZHCROPS INDEX
# ============================================================

print("\nLoading BreizhCrops index...")

dataset = bzh.BreizhCrops(
    region=REGION,
    root=str(DATA_DIR),
    year=YEAR,
    level=LEVEL,
    verbose=False,
    preload_ram=False
)

index = pd.read_csv(dataset.indexfile)

required_columns = [
    "id",
    "classid",
    "classname",
    "path"
]

missing_columns = [
    col for col in required_columns
    if col not in index.columns
]

if missing_columns:
    raise ValueError(
        f"Missing index columns: {missing_columns}"
    )

print("Total index records:", len(index))


# ============================================================
# 6. EXTRACT FEATURES FROM ORIGINAL HDF5 DATA
# ============================================================

print("\nStarting RF-02 feature extraction...")

X_list = []
y_list = []
groups_list = []

feature_names_reference = None

selected_index = index[
    index["classid"].astype(int).isin(CLASS_IDS)
].copy()

print(
    "Records belonging to six selected classes:",
    len(selected_index)
)

start_time = time.time()

with h5py.File(H5_PATH, "r") as h5:

    for position, row in enumerate(
        selected_index.itertuples(index=False),
        start=1
    ):

        field_id = int(row.id)
        class_id = int(row.classid)
        h5_path = str(row.path)

        if h5_path not in h5:
            raise KeyError(
                f"HDF5 field not found: {h5_path}"
            )

        raw = h5[h5_path][:]

        feature_vector, feature_names = extract_features(raw)

        if feature_names_reference is None:

            feature_names_reference = feature_names

        elif feature_names != feature_names_reference:

            raise ValueError(
                "Feature names/order changed between fields."
            )

        X_list.append(feature_vector)
        y_list.append(class_id)
        groups_list.append(field_id)

        if position % 5000 == 0:

            elapsed = time.time() - start_time

            print(
                f"Processed {position:,}/"
                f"{len(selected_index):,} fields | "
                f"Elapsed: {elapsed / 60:.1f} minutes"
            )


# Convert to arrays.
X = np.asarray(X_list, dtype=np.float32)
y = np.asarray(y_list, dtype=np.int64)
groups = np.asarray(groups_list, dtype=np.int64)

print("\nFeature extraction completed.")

print("Feature matrix shape:", X.shape)
print("Labels shape:", y.shape)
print("Groups shape:", groups.shape)
print("Number of features:", len(feature_names_reference))


# ============================================================
# 7. DATA VALIDATION
# ============================================================

if not np.isfinite(X).all():
    raise ValueError(
        "Feature matrix contains NaN or infinity."
    )

if len(np.unique(groups)) != len(groups):
    raise ValueError(
        "Duplicate field IDs detected."
    )

if not np.array_equal(
    groups,
    selected_index["id"].to_numpy(dtype=np.int64)
):
    raise ValueError(
        "Field ordering does not match selected index ordering."
    )

print("\nClass distribution:")

for class_id in CLASS_IDS:

    count = int(np.sum(y == class_id))

    print(
        f"{CLASS_NAMES[class_id]}: {count:,}"
    )


# ============================================================
# 8. SAME GROUPED TRAIN/TEST SPLIT AS RF-01
# ============================================================

print("\nCreating grouped train/test split...")

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

train_indices, test_indices = next(
    splitter.split(X, y, groups)
)

X_train = X[train_indices]
X_test = X[test_indices]

y_train = y[train_indices]
y_test = y[test_indices]

train_groups = groups[train_indices]
test_groups = groups[test_indices]

overlap = set(train_groups).intersection(
    set(test_groups)
)

if overlap:
    raise RuntimeError(
        "Field leakage detected between train and test."
    )

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Unique training fields:", len(train_groups))
print("Unique testing fields:", len(test_groups))

print("Field overlap:", len(overlap))


# ============================================================
# 9. TRAIN RANDOM FOREST
# ============================================================

print("\nTraining RF-02 Random Forest...")

model = RandomForestClassifier(
    n_estimators=N_ESTIMATORS,
    max_depth=MAX_DEPTH,
    min_samples_leaf=MIN_SAMPLES_LEAF,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

training_start = time.time()

model.fit(X_train, y_train)

training_seconds = time.time() - training_start

print(
    f"Training completed in "
    f"{training_seconds / 60:.2f} minutes."
)


# ============================================================
# 10. EVALUATION
# ============================================================

print("\nEvaluating RF-02...")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nRF-02 Accuracy:", round(accuracy, 5))

report = classification_report(
    y_test,
    y_pred,
    labels=CLASS_IDS,
    target_names=[
        CLASS_NAMES[c] for c in CLASS_IDS
    ],
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

confusion = confusion_matrix(
    y_test,
    y_pred,
    labels=CLASS_IDS
)

confusion_df = pd.DataFrame(
    confusion,
    index=[CLASS_NAMES[c] for c in CLASS_IDS],
    columns=[CLASS_NAMES[c] for c in CLASS_IDS]
)

print("\nClassification report:")
print(report_df)

print("\nConfusion matrix:")
print(confusion_df)


# ============================================================
# 11. FEATURE IMPORTANCE
# ============================================================

importance_df = pd.DataFrame({
    "feature": feature_names_reference,
    "importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    "importance",
    ascending=False
)

print("\nTop 20 important features:")
print(importance_df.head(20).to_string(index=False))


# ============================================================
# 12. TEST PREDICTIONS
# ============================================================

predictions_df = pd.DataFrame({
    "field_id": groups[test_indices],
    "actual_class_id": y_test,
    "predicted_class_id": y_pred,
    "actual_class": [
        CLASS_NAMES[int(v)] for v in y_test
    ],
    "predicted_class": [
        CLASS_NAMES[int(v)] for v in y_pred
    ]
})


# ============================================================
# 13. SPLIT MANIFEST
# ============================================================

split_manifest = pd.DataFrame({
    "field_id": groups,
    "class_id": y,
    "split": [
        "train" if i in set(train_indices) else "test"
        for i in range(len(groups))
    ]
})


# ============================================================
# 14. EXPERIMENT METADATA
# ============================================================

metadata = {
    "experiment": "RF-02 Temporal Feature-Enhanced Random Forest",
    "dataset": "BreizhCrops",
    "region": REGION,
    "year": YEAR,
    "level": LEVEL,
    "classes": CLASS_NAMES,
    "class_ids": CLASS_IDS,
    "source": "Original HDF5 observations",
    "hdf5_columns": {
        "timestamp": 0,
        "spectral_bands": BANDS,
        "additional_columns": ["CLD", "EDG", "SAT"]
    },
    "reflectance_scaling": 0.0001,
    "features": feature_names_reference,
    "feature_count": int(X.shape[1]),
    "record_count": int(len(X)),
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test)),
    "training_unique_fields": int(len(train_groups)),
    "testing_unique_fields": int(len(test_groups)),
    "field_overlap": int(len(overlap)),
    "split": "First fold of StratifiedGroupKFold",
    "n_splits": 5,
    "random_state": RANDOM_STATE,
    "model": {
        "type": "RandomForestClassifier",
        "n_estimators": N_ESTIMATORS,
        "max_depth": MAX_DEPTH,
        "min_samples_leaf": MIN_SAMPLES_LEAF,
        "class_weight": "balanced"
    },
    "accuracy": float(accuracy),
    "training_seconds": float(training_seconds)
}


# ============================================================
# 15. SAVE ALL RF-02 OUTPUTS
# ============================================================

print("\nSaving RF-02 outputs...")

report_df.to_csv(REPORT_PATH)

confusion_df.to_csv(CONFUSION_PATH)

importance_df.to_csv(
    IMPORTANCE_PATH,
    index=False
)

predictions_df.to_csv(
    PREDICTIONS_PATH,
    index=False
)

split_manifest.to_csv(
    SPLIT_PATH,
    index=False
)

with open(METADATA_PATH, "w", encoding="utf-8") as f:

    json.dump(
        metadata,
        f,
        indent=4
    )

joblib.dump(
    model,
    MODEL_PATH,
    compress=3
)

print("\n========================================")
print("RF-02 EXPERIMENT COMPLETED SUCCESSFULLY")
print("========================================")

print("Accuracy:", round(accuracy, 5))
print("Feature count:", X.shape[1])
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nSaved files:")

for path in OUTPUT_FILES:
    print(path)

print("\nExisting RF-01 files were not modified.")
