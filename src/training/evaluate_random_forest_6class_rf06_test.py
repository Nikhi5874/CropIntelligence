
from pathlib import Path
import gc
import json
import time

import h5py
import joblib
import numpy as np
import pandas as pd
import breizhcrops as bzh

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

# ============================================================
# RF-06 FINAL TEST EVALUATION
#
# Loads the saved RF-06 model.
# Reproduces the exact RF-06 feature extraction.
# Evaluates ONLY the reserved test partition.
# Does not train or modify any model.
# Does not overwrite existing experiment outputs.
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "data" / "raw" / "breizhcrops_official"
H5_PATH = DATA_DIR / "2017" / "L2A" / "frh01.h5"

MODEL_PATH = PROJECT_DIR / "models" / "rf06" / "rf06_selected_model.joblib"

SPLIT_PATH = PROJECT_DIR / "reports" / "rf04" / "rf04_split_manifest.csv"

REPORT_DIR = PROJECT_DIR / "reports" / "rf06_test_evaluation"

OUTPUTS = [
    REPORT_DIR / "rf06_test_classification_report.csv",
    REPORT_DIR / "rf06_test_confusion_matrix.csv",
    REPORT_DIR / "rf06_test_predictions.csv",
    REPORT_DIR / "rf06_test_summary.json",
]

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
    8: "temporary meadows",
}

BANDS = [
    "B2", "B3", "B4", "B5", "B6",
    "B7", "B8", "B8A", "B11", "B12",
]

SEASONS = {
    "winter": [12, 1, 2],
    "spring": [3, 4, 5],
    "summer": [6, 7, 8],
    "autumn": [9, 10, 11],
}

# ============================================================
# SAFETY CHECKS
# ============================================================

if not H5_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {H5_PATH}")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"RF-06 model not found: {MODEL_PATH}")

if not SPLIT_PATH.exists():
    raise FileNotFoundError(f"Split manifest not found: {SPLIT_PATH}")

existing_outputs = [str(path) for path in OUTPUTS if path.exists()]

if existing_outputs:
    raise FileExistsError(
        "Evaluation output files already exist. Nothing was overwritten:\n"
        + "\n".join(existing_outputs)
    )

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FEATURE EXTRACTION HELPERS
# Kept identical to RF-06.
# ============================================================

def safe_ratio(numerator, denominator):
    result = np.full(numerator.shape, np.nan, dtype=np.float64)

    np.divide(
        numerator,
        denominator,
        out=result,
        where=np.abs(denominator) > 1e-8,
    )

    return result


def calculate_indices(spectra):
    red = spectra[:, 2]
    red_edge = spectra[:, 3]
    nir = spectra[:, 6]
    nir_narrow = spectra[:, 7]
    swir1 = spectra[:, 8]

    return {
        "NDVI": safe_ratio(nir - red, nir + red),
        "NDMI": safe_ratio(nir - swir1, nir + swir1),
        "NDRE": safe_ratio(
            nir_narrow - red_edge,
            nir_narrow + red_edge,
        ),
    }


def calculate_slope(days, values):
    valid = np.isfinite(values)

    x = np.asarray(days, dtype=np.float64)[valid]
    y = np.asarray(values, dtype=np.float64)[valid]

    if len(x) < 2:
        return 0.0

    x_centered = x - np.mean(x)
    y_centered = y - np.mean(y)

    denominator = np.sum(x_centered ** 2)

    if denominator <= 0:
        return 0.0

    return float(
        np.sum(x_centered * y_centered) / denominator
    )


# ============================================================
# EXACT RF-06 FEATURE EXTRACTION
# Returns 114 features in the original RF-06 order.
# ============================================================

def extract_features_rf06(raw):

    if raw.ndim != 2 or raw.shape[1] != 14:
        raise ValueError(f"Unexpected HDF5 field shape: {raw.shape}")

    valid_mask = np.isfinite(raw).all(axis=1)
    raw = raw[valid_mask]

    if len(raw) < 2:
        raise ValueError("Fewer than two valid observations.")

    timestamps = raw[:, 0].astype(np.int64)
    dates = pd.to_datetime(timestamps, unit="ns", errors="coerce")

    date_valid = ~dates.isna()

    raw = raw[date_valid]
    dates = dates[date_valid]

    if len(dates) < 2:
        raise ValueError("Fewer than two valid acquisition dates.")

    order = np.argsort(dates.asi8, kind="stable")

    dates = dates[order]
    raw = raw[order]

    spectra = raw[:, 1:11].astype(np.float64) * 1e-4

    features = {}
    names = []

    # 1. Global spectral statistics: 40 features

    statistics = {
        "mean": np.mean(spectra, axis=0),
        "std": np.std(spectra, axis=0),
        "min": np.min(spectra, axis=0),
        "max": np.max(spectra, axis=0),
    }

    for stat_name, values in statistics.items():
        for band_idx, band in enumerate(BANDS):
            name = f"{band}_{stat_name}"
            features[name] = float(values[band_idx])
            names.append(name)

    # 2. Seasonal spectral means: 40 features

    months = dates.month.to_numpy()
    global_band_mean = np.mean(spectra, axis=0)

    for season_name, season_months in SEASONS.items():

        mask = np.isin(months, season_months)

        season_mean = (
            np.mean(spectra[mask], axis=0)
            if mask.any()
            else global_band_mean
        )

        for band_idx, band in enumerate(BANDS):
            name = f"{season_name}_{band}_mean"
            features[name] = float(season_mean[band_idx])
            names.append(name)

    # 3. Vegetation-index statistics: 12 features

    indices = calculate_indices(spectra)

    for index_name, values in indices.items():

        valid_values = values[np.isfinite(values)]

        if len(valid_values) == 0:
            valid_values = np.array([0.0], dtype=np.float64)

        index_stats = {
            "mean": np.mean(valid_values),
            "std": np.std(valid_values),
            "min": np.min(valid_values),
            "max": np.max(valid_values),
        }

        for stat_name, value in index_stats.items():
            name = f"{index_name}_{stat_name}"
            features[name] = float(value)
            names.append(name)

    # 4. Original RF-04 day-of-year slopes: 3 features

    old_days = dates.day_of_year.to_numpy(dtype=np.float64)

    for index_name, values in indices.items():
        name = f"{index_name}_slope_per_day"
        features[name] = calculate_slope(old_days, values)
        names.append(name)

    # 5. Original RF-04 NDVI peak day: 1 feature

    ndvi = indices["NDVI"]
    valid_ndvi = np.isfinite(ndvi)

    if valid_ndvi.any():

        valid_positions = np.where(valid_ndvi)[0]

        peak_position = valid_positions[
            np.argmax(ndvi[valid_ndvi])
        ]

        peak_day_of_year = float(old_days[peak_position])

    else:
        peak_day_of_year = 0.0

    features["NDVI_peak_day_of_year"] = peak_day_of_year
    names.append("NDVI_peak_day_of_year")

    # 6. Corrected elapsed-day slopes: 3 features

    elapsed_days = (
        (dates - dates[0]).total_seconds().to_numpy(dtype=np.float64)
        / 86400.0
    )

    for index_name, values in indices.items():
        name = f"{index_name}_elapsed_slope_per_day"
        features[name] = calculate_slope(elapsed_days, values)
        names.append(name)

    # 7. Peak value and peak elapsed timing: 6 features

    for index_name in ["NDVI", "NDMI", "NDRE"]:

        values = indices[index_name]
        valid = np.isfinite(values)

        if valid.any():

            valid_positions = np.where(valid)[0]

            peak_position = valid_positions[
                np.argmax(values[valid])
            ]

            peak_value = float(values[peak_position])
            peak_elapsed_day = float(elapsed_days[peak_position])

        else:
            peak_value = 0.0
            peak_elapsed_day = 0.0

        value_name = f"{index_name}_peak_value"
        timing_name = f"{index_name}_peak_elapsed_day"

        features[value_name] = peak_value
        features[timing_name] = peak_elapsed_day

        names.extend([value_name, timing_name])

    # 8. Vegetation dynamics: 6 features

    for index_name in ["NDVI", "NDMI", "NDRE"]:

        values = indices[index_name]

        valid_positions = np.where(np.isfinite(values))[0]

        if len(valid_positions) >= 2:

            chronological_values = values[valid_positions]

            growth_range = float(
                np.max(chronological_values)
                - np.min(chronological_values)
            )

            first_to_last_change = float(
                chronological_values[-1]
                - chronological_values[0]
            )

        else:
            growth_range = 0.0
            first_to_last_change = 0.0

        range_name = f"{index_name}_growth_range"
        change_name = f"{index_name}_first_to_last_change"

        features[range_name] = growth_range
        features[change_name] = first_to_last_change

        names.extend([range_name, change_name])

    # 9. Observation coverage: 3 features

    observation_count = len(dates)
    date_span = float((dates[-1] - dates[0]).days)

    average_gap = (
        date_span / (observation_count - 1)
        if observation_count > 1
        else 0.0
    )

    features["observation_count"] = float(observation_count)
    features["date_span_days"] = date_span
    features["average_observation_gap_days"] = float(average_gap)

    names.extend([
        "observation_count",
        "date_span_days",
        "average_observation_gap_days",
    ])

    vector = np.array(
        [features[name] for name in names],
        dtype=np.float32,
    )

    if not np.isfinite(vector).all():
        raise ValueError("Extracted feature vector contains NaN or infinity.")

    return vector, names


# ============================================================
# LOAD SAVED RF-06 MODEL
# ============================================================

print("\nLoading saved RF-06 model...")

model_bundle = joblib.load(MODEL_PATH)

required_bundle_keys = {
    "model",
    "selected_experiment",
    "selected_features",
    "selected_feature_indices",
    "feature_order",
    "class_ids",
    "class_names",
}

missing_keys = required_bundle_keys - set(model_bundle)

if missing_keys:
    raise ValueError(f"Model bundle missing keys: {missing_keys}")

model = model_bundle["model"]

selected_features = list(model_bundle["selected_features"])
selected_feature_indices = list(
    model_bundle["selected_feature_indices"]
)

saved_feature_order = list(model_bundle["feature_order"])

if len(saved_feature_order) != 114:
    raise ValueError(
        f"Expected 114 saved feature names; got {len(saved_feature_order)}"
    )

if len(selected_features) != 105:
    raise ValueError(
        f"Expected 105 selected RF-06 features; got {len(selected_features)}"
    )

if len(selected_feature_indices) != len(selected_features):
    raise ValueError("Selected feature/index lengths do not match.")

recomputed_indices = [
    saved_feature_order.index(name)
    for name in selected_features
]

if recomputed_indices != selected_feature_indices:
    raise ValueError(
        "Saved selected feature indices do not match saved feature names."
    )

if list(model_bundle["class_ids"]) != CLASS_IDS:
    raise ValueError("Saved model class IDs do not match evaluation classes.")

if model.n_features_in_ != len(selected_features):
    raise ValueError(
        "Model input feature count does not match selected feature count."
    )

print("Selected experiment:", model_bundle["selected_experiment"])
print("Selected feature count:", len(selected_features))
print("Class weight:", model_bundle.get("selected_class_weight"))


# ============================================================
# LOAD DATASET INDEX AND TEST SPLIT
# ============================================================

print("\nLoading BreizhCrops dataset index...")

dataset = bzh.BreizhCrops(
    region=REGION,
    root=str(DATA_DIR),
    year=YEAR,
    level=LEVEL,
    verbose=False,
    preload_ram=False,
)

index = pd.read_csv(dataset.indexfile)

required_columns = {"id", "classid", "path"}

if not required_columns.issubset(index.columns):
    raise ValueError(
        f"Dataset index missing columns: {required_columns - set(index.columns)}"
    )

selected_index = index[
    index["classid"].astype(int).isin(CLASS_IDS)
].copy().reset_index(drop=True)

manifest = pd.read_csv(SPLIT_PATH)

manifest_required = {"field_id", "class_id", "split"}

if not manifest_required.issubset(manifest.columns):
    raise ValueError("RF-04 split manifest is missing required columns.")

if manifest["field_id"].duplicated().any():
    raise ValueError("Duplicate field IDs in split manifest.")

manifest = manifest.copy()

manifest["field_id"] = manifest["field_id"].astype(np.int64)
manifest["class_id"] = manifest["class_id"].astype(np.int64)

if set(manifest["split"].unique()) != {"train", "validation", "test"}:
    raise ValueError("Manifest must contain train, validation and test splits.")

index_ids = selected_index["id"].to_numpy(dtype=np.int64)
manifest_ids = manifest["field_id"].to_numpy(dtype=np.int64)

if set(index_ids) != set(manifest_ids):
    raise ValueError("Dataset and RF-04 manifest field IDs do not match.")

manifest_lookup = manifest.set_index("field_id")

manifest_labels = manifest_lookup.loc[
    index_ids, "class_id"
].to_numpy()

index_labels = selected_index["classid"].to_numpy(dtype=np.int64)

if not np.array_equal(manifest_labels, index_labels):
    raise ValueError("Dataset labels do not match split manifest labels.")

split_labels = manifest_lookup.loc[index_ids, "split"].to_numpy()

test_idx = np.flatnonzero(split_labels == "test")

if len(test_idx) == 0:
    raise ValueError("Test partition is empty.")

test_index = selected_index.iloc[test_idx].reset_index(drop=True)

y_test = test_index["classid"].to_numpy(dtype=np.int64)
test_ids = test_index["id"].to_numpy(dtype=np.int64)

if set(np.unique(y_test)) != set(CLASS_IDS):
    raise ValueError("Test partition does not contain all six classes.")

print("\nTest fields:", len(test_index))
print("Test class distribution:")
print(
    pd.Series(
        [CLASS_NAMES[int(value)] for value in y_test]
    ).value_counts().to_string()
)


# ============================================================
# EXTRACT TEST FEATURES ONLY
# ============================================================

print("\nExtracting features for reserved test fields...")

X_test_rows = []
reference_names = None

started = time.time()

with h5py.File(H5_PATH, "r") as h5:

    for position, row in enumerate(
        test_index.itertuples(index=False),
        start=1,
    ):

        h5_path = str(row.path)

        if h5_path not in h5:
            raise KeyError(f"HDF5 field not found: {h5_path}")

        vector, names = extract_features_rf06(h5[h5_path][:])

        if reference_names is None:
            reference_names = names

        elif names != reference_names:
            raise RuntimeError(
                "Feature names/order changed between test fields."
            )

        X_test_rows.append(vector)

        if position % 5000 == 0:
            elapsed = (time.time() - started) / 60.0

            print(
                f"Processed {position:,}/{len(test_index):,} "
                f"test fields | {elapsed:.1f} minutes"
            )

X_test = np.asarray(X_test_rows, dtype=np.float32)

del X_test_rows
gc.collect()

print("\nTest feature extraction completed.")
print("Test feature matrix:", X_test.shape)

if X_test.shape != (len(test_index), 114):
    raise RuntimeError(
        f"Expected test matrix with 114 features; got {X_test.shape}"
    )

if reference_names != saved_feature_order:
    raise RuntimeError(
        "Extracted feature order does not match the saved RF-06 model."
    )

if not np.isfinite(X_test).all():
    raise ValueError("Test feature matrix contains NaN or infinity.")


# ============================================================
# SELECT EXACT 105 FEATURES AND PREDICT
# ============================================================

print("\nSelecting the exact RF-06 features...")

X_test_selected = X_test[:, selected_feature_indices]

if X_test_selected.shape[1] != model.n_features_in_:
    raise RuntimeError("Selected test feature count does not match model.")

print("Selected test matrix:", X_test_selected.shape)

print("\nRunning RF-06 predictions...")

prediction_start = time.time()

y_pred = model.predict(X_test_selected)

prediction_seconds = time.time() - prediction_start

if len(y_pred) != len(y_test):
    raise RuntimeError("Prediction count does not match test labels.")

print("Predictions completed.")


# ============================================================
# FINAL TEST METRICS
# ============================================================

test_accuracy = float(
    accuracy_score(y_test, y_pred)
)

test_macro_f1 = float(
    f1_score(
        y_test,
        y_pred,
        labels=CLASS_IDS,
        average="macro",
        zero_division=0,
    )
)

test_weighted_f1 = float(
    f1_score(
        y_test,
        y_pred,
        labels=CLASS_IDS,
        average="weighted",
        zero_division=0,
    )
)

test_report = classification_report(
    y_test,
    y_pred,
    labels=CLASS_IDS,
    target_names=[CLASS_NAMES[class_id] for class_id in CLASS_IDS],
    output_dict=True,
    zero_division=0,
)

test_report_df = pd.DataFrame(test_report).transpose()

test_cm = confusion_matrix(
    y_test,
    y_pred,
    labels=CLASS_IDS,
)

test_cm_df = pd.DataFrame(
    test_cm,
    index=[CLASS_NAMES[class_id] for class_id in CLASS_IDS],
    columns=[CLASS_NAMES[class_id] for class_id in CLASS_IDS],
)

test_predictions_df = pd.DataFrame({
    "field_id": test_ids,
    "actual_class_id": y_test,
    "predicted_class_id": y_pred,
    "actual_class": [
        CLASS_NAMES[int(value)] for value in y_test
    ],
    "predicted_class": [
        CLASS_NAMES[int(value)] for value in y_pred
    ],
    "correct": y_test == y_pred,
})


# ============================================================
# SAVE FINAL EVALUATION REPORTS
# ============================================================

summary = {
    "experiment": "RF-06 final test evaluation",
    "dataset": "BreizhCrops",
    "region": REGION,
    "year": YEAR,
    "level": LEVEL,

    "model_path": str(MODEL_PATH),
    "selected_experiment": model_bundle["selected_experiment"],
    "selected_feature_count": len(selected_features),
    "selected_class_weight": model_bundle.get("selected_class_weight"),

    "class_ids": CLASS_IDS,
    "class_names": CLASS_NAMES,

    "test_records": int(len(y_test)),

    "test_accuracy": test_accuracy,
    "test_macro_f1": test_macro_f1,
    "test_weighted_f1": test_weighted_f1,

    "prediction_seconds": float(prediction_seconds),

    "test_evaluated": True,

    "methodology_notes": [
        "The saved RF-06 model was loaded without retraining.",
        "The exact saved feature order and selected feature indices were verified.",
        "Only fields assigned to the reserved test partition were evaluated.",
        "No model tuning or feature selection was performed using test results.",
        "The same reserved test partition was previously evaluated during RF-04.",
        "Therefore, this is an RF-06 test evaluation but not a pristine project-wide holdout.",
        "Results should be interpreted with that historical test-set exposure in mind.",
    ],
}

print("\nSaving evaluation reports...")

test_report_df.to_csv(OUTPUTS[0])
test_cm_df.to_csv(OUTPUTS[1])
test_predictions_df.to_csv(OUTPUTS[2], index=False)

with open(OUTPUTS[3], "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)


# ============================================================
# COMPLETION SUMMARY
# ============================================================

print("\n" + "=" * 68)
print("RF-06 FINAL TEST EVALUATION COMPLETED")
print("=" * 68)

print(f"\nTest fields: {len(y_test):,}")
print(f"Accuracy: {test_accuracy:.4%}")
print(f"Macro F1: {test_macro_f1:.4%}")
print(f"Weighted F1: {test_weighted_f1:.4%}")

print("\nClassification report:")
print(test_report_df.to_string())

print("\nConfusion matrix:")
print(test_cm_df.to_string())

print("\nSaved files:")

for path in OUTPUTS:
    print(path)

print("\nRF-06 model was not modified.")
print("RF-01 through RF-06 development outputs were not modified.")
print("No training or test-based tuning was performed.")
print("=" * 68)
