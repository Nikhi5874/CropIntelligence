
from pathlib import Path
import json
import time
import gc

import h5py
import joblib
import numpy as np
import pandas as pd
import breizhcrops as bzh

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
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
# 2. RF-03 OUTPUT FILES
# ============================================================

MODEL_PATH = MODEL_DIR / "crop_random_forest_6class_rf03_best.joblib"

COMPARISON_PATH = REPORT_DIR / "rf03_feature_ablation_results.csv"
CONFUSION_PATH = REPORT_DIR / "rf03_best_confusion_matrix.csv"
IMPORTANCE_PATH = REPORT_DIR / "rf03_best_feature_importance.csv"
METADATA_PATH = REPORT_DIR / "rf03_experiment_metadata.json"
PREDICTIONS_PATH = REPORT_DIR / "rf03_best_test_predictions.csv"
SPLIT_PATH = REPORT_DIR / "rf03_split_manifest.csv"

REPORT_PATHS = {
    "RF-03A": REPORT_DIR / "rf03A_classification_report.csv",
    "RF-03B": REPORT_DIR / "rf03B_classification_report.csv",
    "RF-03C": REPORT_DIR / "rf03C_classification_report.csv",
    "RF-03D": REPORT_DIR / "rf03D_classification_report.csv"
}

OUTPUT_FILES = [
    MODEL_PATH,
    COMPARISON_PATH,
    CONFUSION_PATH,
    IMPORTANCE_PATH,
    METADATA_PATH,
    PREDICTIONS_PATH,
    SPLIT_PATH,
    *REPORT_PATHS.values()
]

existing_files = [str(p) for p in OUTPUT_FILES if p.exists()]

if existing_files:
    raise FileExistsError(
        "RF-03 output files already exist. Nothing was overwritten:\n"
        + "\n".join(existing_files)
    )

if not H5_PATH.exists():
    raise FileNotFoundError(f"HDF5 file not found: {H5_PATH}")


# ============================================================
# 3. VEGETATION INDICES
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
# 4. TEMPORAL SLOPE
# ============================================================

def calculate_slope(days, values):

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


# ============================================================
# 5. EXTRACT ALL 99 FEATURES
# ============================================================

def extract_features(raw):

    if raw.ndim != 2 or raw.shape[1] != 14:
        raise ValueError(
            f"Unexpected HDF5 shape: {raw.shape}"
        )

    valid_mask = np.isfinite(raw).all(axis=1)
    raw = raw[valid_mask]

    if len(raw) < 2:
        raise ValueError("Insufficient valid observations.")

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
        raise ValueError("Insufficient valid acquisition dates.")

    order = np.argsort(dates.asi8, kind="stable")

    dates = dates[order]
    raw = raw[order]

    spectra = raw[:, 1:11].astype(np.float64) * 1e-4

    if not np.isfinite(spectra).all():
        raise ValueError("Invalid spectral values.")

    features = {}
    feature_names = []

    # A. Global spectral statistics: 40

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

    # B. Seasonal spectral means: 40

    months = dates.month.to_numpy()
    global_band_mean = np.mean(spectra, axis=0)

    for season_name, season_months in SEASONS.items():

        season_mask = np.isin(months, season_months)

        if season_mask.any():
            season_mean = np.mean(
                spectra[season_mask],
                axis=0
            )
        else:
            season_mean = global_band_mean

        for band_idx, band in enumerate(BANDS):

            name = f"{season_name}_{band}_mean"

            features[name] = float(season_mean[band_idx])
            feature_names.append(name)

    # C. Vegetation index statistics: 12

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

    # D. Temporal slopes: 3

    days = dates.day_of_year.to_numpy().astype(np.float64)

    for index_name, values in indices.items():

        name = f"{index_name}_slope_per_day"

        features[name] = calculate_slope(days, values)
        feature_names.append(name)

    # E. Peak NDVI timing: 1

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

    # F. Observation and coverage: 3

    observation_count = len(dates)

    date_span = float(
        (dates[-1] - dates[0]).days
    )

    if observation_count > 1:
        average_gap = date_span / (observation_count - 1)
    else:
        average_gap = 0.0

    features["observation_count"] = float(observation_count)
    features["date_span_days"] = date_span
    features["average_observation_gap_days"] = float(average_gap)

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
        raise ValueError("Feature vector contains invalid values.")

    return feature_vector, feature_names


# ============================================================
# 6. LOAD DATASET INDEX
# ============================================================

print("\nLoading BreizhCrops dataset index...")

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

selected_index = index[
    index["classid"].astype(int).isin(CLASS_IDS)
].copy()

print("Total dataset records:", len(index))
print("Selected six-class records:", len(selected_index))


# ============================================================
# 7. EXTRACT FEATURES ONCE
# ============================================================

print("\nStarting RF-03 feature extraction...")

X_list = []
y_list = []
groups_list = []

feature_names_reference = None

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


X = np.asarray(X_list, dtype=np.float32)
y = np.asarray(y_list, dtype=np.int64)
groups = np.asarray(groups_list, dtype=np.int64)

del X_list, y_list, groups_list
gc.collect()

print("\nFeature extraction completed.")
print("Feature matrix:", X.shape)
print("Number of features:", len(feature_names_reference))

if X.shape[1] != 99:
    raise RuntimeError(
        f"Expected 99 features, obtained {X.shape[1]}."
    )


# ============================================================
# 8. DATA VALIDATION
# ============================================================

if not np.isfinite(X).all():
    raise ValueError("Feature matrix contains NaN or infinity.")

if len(np.unique(groups)) != len(groups):
    raise ValueError("Duplicate field IDs detected.")

if not np.array_equal(
    groups,
    selected_index["id"].to_numpy(dtype=np.int64)
):
    raise ValueError("Field ordering does not match dataset index.")

print("\nClass distribution:")

for class_id in CLASS_IDS:

    count = int(np.sum(y == class_id))

    print(f"{CLASS_NAMES[class_id]}: {count:,}")


# ============================================================
# 9. DEFINE FEATURE GROUPS
# ============================================================

global_features = [
    name for name in feature_names_reference
    if name.split("_")[0] in BANDS
]

seasonal_features = [
    name for name in feature_names_reference
    if name.startswith((
        "winter_", "spring_", "summer_", "autumn_"
    ))
]

vegetation_features = [
    name for name in feature_names_reference
    if name.startswith(("NDVI_", "NDMI_", "NDRE_"))
    and name.split("_")[-1] in {"mean", "std", "min", "max"}
]

if (
    len(global_features) != 40
    or len(seasonal_features) != 40
    or len(vegetation_features) != 12
):
    raise RuntimeError(
        "Feature group counts are incorrect. "
        f"Global={len(global_features)}, "
        f"Seasonal={len(seasonal_features)}, "
        f"Vegetation={len(vegetation_features)}"
    )

feature_configurations = {
    "RF-03A": global_features,

    "RF-03B": (
        global_features + seasonal_features
    ),

    "RF-03C": (
        global_features + vegetation_features
    ),

    "RF-03D": feature_names_reference
}

expected_counts = {
    "RF-03A": 40,
    "RF-03B": 80,
    "RF-03C": 52,
    "RF-03D": 99
}

for experiment, names in feature_configurations.items():

    if len(names) != expected_counts[experiment]:
        raise RuntimeError(
            f"{experiment} expected "
            f"{expected_counts[experiment]} features, "
            f"got {len(names)}."
        )

print("\nFeature configurations:")

for experiment, names in feature_configurations.items():
    print(f"{experiment}: {len(names)} features")


# ============================================================
# 10. CREATE SAME GROUPED TRAIN/TEST SPLIT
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

y_train = y[train_indices]
y_test = y[test_indices]

train_groups = groups[train_indices]
test_groups = groups[test_indices]

overlap = set(train_groups).intersection(set(test_groups))

if overlap:
    raise RuntimeError(
        "Field leakage detected between train and test."
    )

print("Training records:", len(train_indices))
print("Testing records:", len(test_indices))
print("Training fields:", len(np.unique(train_groups)))
print("Testing fields:", len(np.unique(test_groups)))
print("Field overlap:", len(overlap))


# ============================================================
# 11. SAVE SPLIT MANIFEST
# ============================================================

is_train = np.zeros(len(groups), dtype=bool)
is_train[train_indices] = True

split_manifest = pd.DataFrame({
    "field_id": groups,
    "class_id": y,
    "split": np.where(is_train, "train", "test")
})


# ============================================================
# 12. TRAIN FOUR ABLATION EXPERIMENTS
# ============================================================

print("\nStarting four RF-03 experiments...")

comparison_results = []
experiment_details = {}

best_macro_f1 = -1.0
best_experiment = None
best_model = None
best_feature_names = None
best_y_pred = None
best_confusion_df = None
best_importance_df = None
best_predictions_df = None

for experiment, selected_features in feature_configurations.items():

    print("\n" + "=" * 55)
    print(f"TRAINING {experiment}")
    print("=" * 55)

    feature_indices = [
        feature_names_reference.index(name)
        for name in selected_features
    ]

    X_train = X[train_indices][:, feature_indices]
    X_test = X[test_indices][:, feature_indices]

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

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    macro_f1 = f1_score(
        y_test,
        y_pred,
        labels=CLASS_IDS,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        y_pred,
        labels=CLASS_IDS,
        average="weighted",
        zero_division=0
    )

    print(f"Features: {len(selected_features)}")
    print(f"Accuracy: {accuracy:.5f}")
    print(f"Macro F1: {macro_f1:.5f}")
    print(f"Weighted F1: {weighted_f1:.5f}")
    print(f"Training time: {training_seconds / 60:.2f} minutes")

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
    report_df.to_csv(REPORT_PATHS[experiment])

    comparison_results.append({
        "experiment": experiment,
        "feature_count": len(selected_features),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "training_seconds": float(training_seconds)
    })

    experiment_details[experiment] = {
        "features": selected_features,
        "feature_count": len(selected_features),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "training_seconds": float(training_seconds)
    }

    # Retain only the best model to limit memory usage.

    if macro_f1 > best_macro_f1:

        best_macro_f1 = macro_f1
        best_experiment = experiment

        best_model = model
        best_feature_names = list(selected_features)
        best_y_pred = y_pred.copy()

        confusion = confusion_matrix(
            y_test,
            y_pred,
            labels=CLASS_IDS
        )

        best_confusion_df = pd.DataFrame(
            confusion,
            index=[CLASS_NAMES[c] for c in CLASS_IDS],
            columns=[CLASS_NAMES[c] for c in CLASS_IDS]
        )

        best_importance_df = pd.DataFrame({
            "feature": selected_features,
            "importance": model.feature_importances_
        }).sort_values(
            "importance",
            ascending=False
        )

        best_predictions_df = pd.DataFrame({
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

    if experiment != best_experiment:
        del model

    gc.collect()


# ============================================================
# 13. COMPARISON RESULTS
# ============================================================

comparison_df = pd.DataFrame(comparison_results)

comparison_df = comparison_df.sort_values(
    by=["macro_f1", "accuracy"],
    ascending=False
)

print("\n" + "=" * 60)
print("RF-03 FEATURE ABLATION COMPARISON")
print("=" * 60)

print(comparison_df.to_string(index=False))

print("\nBest experiment:", best_experiment)
print("Best macro F1:", round(best_macro_f1, 5))


# ============================================================
# 14. SAVE BEST MODEL AND RESULTS
# ============================================================

print("\nSaving RF-03 outputs...")

comparison_df.to_csv(
    COMPARISON_PATH,
    index=False
)

best_confusion_df.to_csv(CONFUSION_PATH)

best_importance_df.to_csv(
    IMPORTANCE_PATH,
    index=False
)

best_predictions_df.to_csv(
    PREDICTIONS_PATH,
    index=False
)

split_manifest.to_csv(
    SPLIT_PATH,
    index=False
)

joblib.dump(
    best_model,
    MODEL_PATH,
    compress=3
)


# ============================================================
# 15. EXPERIMENT METADATA
# ============================================================

metadata = {
    "experiment": "RF-03 Feature Ablation Study",
    "dataset": "BreizhCrops",
    "region": REGION,
    "year": YEAR,
    "level": LEVEL,
    "source": "Original HDF5 observations",
    "reflectance_scaling": 0.0001,
    "classes": CLASS_NAMES,
    "class_ids": CLASS_IDS,
    "record_count": int(len(X)),
    "feature_count_full": int(X.shape[1]),
    "training_records": int(len(train_indices)),
    "testing_records": int(len(test_indices)),
    "training_unique_fields": int(len(np.unique(train_groups))),
    "testing_unique_fields": int(len(np.unique(test_groups))),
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
    "experiments": experiment_details,
    "best_experiment": best_experiment,
    "best_macro_f1": float(best_macro_f1),
    "best_model_features": best_feature_names,
    "methodology_note": (
        "All experiments use the same original HDF5 observations, "
        "field-level train/test split, and Random Forest settings. "
        "The ablation configurations compare selected feature groups."
    )
}

with open(METADATA_PATH, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)


# ============================================================
# 16. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("RF-03 COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nExperiment comparison:")
print(comparison_df.to_string(index=False))

print("\nBest experiment:", best_experiment)
print("Best model feature count:", len(best_feature_names))

print("\nSaved model:")
print(MODEL_PATH)

print("\nSaved reports:")
for path in OUTPUT_FILES:
    print(path)

print("\nRF-01 and RF-02 files were not modified.")
