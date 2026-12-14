from pathlib import Path
import gc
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
    confusion_matrix,
    f1_score,
)

# ============================================================
# RF-05: TEMPORAL FEATURE IMPROVEMENT EXPERIMENT
#
# Uses the existing RF-04 train/validation/test field split.
# Uses TRAIN for fitting and VALIDATION for feature selection.
# Does NOT evaluate or use the RF-04 test partition.
# RF-01 through RF-04 files are not modified.
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "data" / "raw" / "breizhcrops_official"
H5_PATH = DATA_DIR / "2017" / "L2A" / "frh01.h5"

REPORT_DIR = PROJECT_DIR / "reports" / "rf06"
MODEL_DIR = PROJECT_DIR / "models" / "rf06"

SPLIT_PATH = PROJECT_DIR / "reports" / "rf04" / "rf04_split_manifest.csv"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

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

# Kept identical to RF-04 for the baseline comparison.
SEASONS = {
    "winter": [12, 1, 2],
    "spring": [3, 4, 5],
    "summer": [6, 7, 8],
    "autumn": [9, 10, 11],
}

RANDOM_STATE = 42
N_ESTIMATORS = 150
MAX_DEPTH = 18
MIN_SAMPLES_LEAF = 2
N_JOBS = 2

# RF-05 writes only these new files. If any exists, stop safely.

# ============================================================
# RF-06 OUTPUT FILES — SEPARATE FROM RF-05
# ============================================================

OUTPUTS = [
    MODEL_DIR / "rf06_selected_model.joblib",
    REPORT_DIR / "rf06_validation_comparison.csv",
    REPORT_DIR / "rf06_validation_classification_report.csv",
    REPORT_DIR / "rf06_validation_confusion_matrix.csv",
    REPORT_DIR / "rf06_validation_predictions.csv",
    REPORT_DIR / "rf06_feature_importance.csv",
    REPORT_DIR / "rf06_experiment_metadata.json",
]

existing_outputs = [str(path) for path in OUTPUTS if path.exists()]

if existing_outputs:
    raise FileExistsError(
        "RF-06 output files already exist. Nothing was overwritten:\n"
        + "\n".join(existing_outputs)
    )


existing_outputs = [str(path) for path in OUTPUTS if path.exists()]
if existing_outputs:
    raise FileExistsError(
        "RF-05 output files already exist. Nothing was overwritten:\n"
        + "\n".join(existing_outputs)
    )

if not H5_PATH.exists():
    raise FileNotFoundError(f"Dataset HDF5 not found: {H5_PATH}")

if not SPLIT_PATH.exists():
    raise FileNotFoundError(f"RF-04 split manifest not found: {SPLIT_PATH}")


def safe_ratio(numerator, denominator):
    """Calculate a ratio while marking near-zero denominators as NaN."""
    result = np.full(numerator.shape, np.nan, dtype=np.float64)
    np.divide(
        numerator,
        denominator,
        out=result,
        where=np.abs(denominator) > 1e-8,
    )
    return result


def calculate_indices(spectra):
    """Calculate NDVI, NDMI and NDRE from the ten Sentinel-2 bands."""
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
    """Ordinary least-squares slope, ignoring invalid index values."""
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

    return float(np.sum(x_centered * y_centered) / denominator)


def extract_features_rf05(raw):
    """
    Extract 114 features:
      - 99 RF-04-compatible features
      - 3 elapsed-day slopes
      - 6 vegetation peak features
      - 6 vegetation dynamics features
    """
    if raw.ndim != 2 or raw.shape[1] != 14:
        raise ValueError(f"Unexpected HDF5 field shape: {raw.shape}")

    # Preserve RF-04's observation-validity rule.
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

    # Sort all observations chronologically.
    order = np.argsort(dates.asi8, kind="stable")
    dates = dates[order]
    raw = raw[order]

    spectra = raw[:, 1:11].astype(np.float64) * 1e-4

    features = {}
    names = []

    # --------------------------------------------------------
    # 1. Global spectral statistics: 40 features
    # --------------------------------------------------------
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

    # --------------------------------------------------------
    # 2. Seasonal spectral means: 40 features
    # Kept identical to RF-04 for baseline comparability.
    # --------------------------------------------------------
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

    # --------------------------------------------------------
    # 3. Vegetation-index statistics: 12 features
    # --------------------------------------------------------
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

    # --------------------------------------------------------
    # 4. Original RF-04 day-of-year slopes: 3 features
    # Kept only to reproduce the 99-feature baseline.
    # --------------------------------------------------------
    old_days = dates.day_of_year.to_numpy(dtype=np.float64)

    for index_name, values in indices.items():
        name = f"{index_name}_slope_per_day"
        features[name] = calculate_slope(old_days, values)
        names.append(name)

    # --------------------------------------------------------
    # 5. Original RF-04 NDVI peak day: 1 feature
    # --------------------------------------------------------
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

    # --------------------------------------------------------
    # 6. Corrected elapsed-day slopes: 3 new features
    # Elapsed days are monotonic, even across year boundaries.
    # --------------------------------------------------------
    elapsed_days = (
        (dates - dates[0]).total_seconds().to_numpy(dtype=np.float64)
        / 86400.0
    )

    for index_name, values in indices.items():
        name = f"{index_name}_elapsed_slope_per_day"
        features[name] = calculate_slope(elapsed_days, values)
        names.append(name)

    # --------------------------------------------------------
    # 7. Peak value and peak elapsed timing: 6 new features
    # --------------------------------------------------------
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

    # --------------------------------------------------------
    # 8. Vegetation dynamics: 6 new features
    # Range and chronological first-to-last change.
    # --------------------------------------------------------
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
                chronological_values[-1] - chronological_values[0]
            )
        else:
            growth_range = 0.0
            first_to_last_change = 0.0

        range_name = f"{index_name}_growth_range"
        change_name = f"{index_name}_first_to_last_change"

        features[range_name] = growth_range
        features[change_name] = first_to_last_change
        names.extend([range_name, change_name])

    # --------------------------------------------------------
    # 9. Observation coverage: 3 original RF-04 features
    # --------------------------------------------------------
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
# LOAD DATASET INDEX AND VALIDATE THE EXISTING SPLIT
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
        f"Dataset index is missing columns: {required_columns - set(index.columns)}"
    )

selected_index = index[
    index["classid"].astype(int).isin(CLASS_IDS)
].copy().reset_index(drop=True)

print("Selected fields:", len(selected_index))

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
    missing_count = len(set(index_ids) - set(manifest_ids))
    extra_count = len(set(manifest_ids) - set(index_ids))
    raise ValueError(
        "Dataset and manifest field IDs differ. "
        f"Missing from manifest={missing_count}; extra={extra_count}"
    )

manifest_lookup = manifest.set_index("field_id")
manifest_labels = manifest_lookup.loc[index_ids, "class_id"].to_numpy()
index_labels = selected_index["classid"].to_numpy(dtype=np.int64)

if not np.array_equal(manifest_labels, index_labels):
    raise ValueError("Class labels do not match between index and manifest.")

split_labels = manifest_lookup.loc[index_ids, "split"].to_numpy()

print("\nPartition counts:")
print(pd.Series(split_labels).value_counts().to_string())


# ============================================================
# EXTRACT FEATURES
# ============================================================

print("\nExtracting RF-05 features from original HDF5 observations...")

X_rows = []
y_rows = []
groups = []
reference_names = None
started = time.time()

with h5py.File(H5_PATH, "r") as h5:
    for position, row in enumerate(
        selected_index.itertuples(index=False),
        start=1,
    ):
        field_id = int(row.id)
        h5_path = str(row.path)

        if h5_path not in h5:
            raise KeyError(f"HDF5 field not found: {h5_path}")

        vector, names = extract_features_rf05(h5[h5_path][:])

        if reference_names is None:
            reference_names = names
        elif names != reference_names:
            raise RuntimeError("Feature names/order changed between fields.")

        X_rows.append(vector)
        y_rows.append(int(row.classid))
        groups.append(field_id)

        if position % 5000 == 0:
            elapsed_minutes = (time.time() - started) / 60.0
            print(
                f"Processed {position:,}/{len(selected_index):,} fields | "
                f"{elapsed_minutes:.1f} minutes"
            )

X = np.asarray(X_rows, dtype=np.float32)
y = np.asarray(y_rows, dtype=np.int64)
groups = np.asarray(groups, dtype=np.int64)

del X_rows, y_rows
gc.collect()

EXPECTED_FEATURE_COUNT = 114

print("\nFeature extraction completed.")
print("Feature matrix shape:", X.shape)
print("Feature count:", len(reference_names))

if X.shape != (len(selected_index), EXPECTED_FEATURE_COUNT):
    raise RuntimeError(
        f"Expected {EXPECTED_FEATURE_COUNT} features; received {X.shape}"
    )

if not np.isfinite(X).all():
    raise ValueError("Feature matrix contains NaN or infinity.")

if len(np.unique(groups)) != len(groups):
    raise ValueError("Duplicate field IDs detected.")

if not np.array_equal(groups, index_ids):
    raise ValueError("Feature row order differs from dataset index.")


# ============================================================
# VERIFY TRAIN / VALIDATION / TEST PARTITIONS
# RF-05 DEVELOPMENT USES TRAIN AND VALIDATION ONLY.
# The RF-04 test partition is not evaluated or used below.
# ============================================================

split_to_indices = {
    name: np.flatnonzero(split_labels == name)
    for name in ("train", "validation", "test")
}

for split_name, indices_for_split in split_to_indices.items():
    if len(indices_for_split) == 0:
        raise ValueError(f"Empty partition: {split_name}")

    present_classes = set(np.unique(y[indices_for_split]))
    if present_classes != set(CLASS_IDS):
        raise ValueError(
            f"{split_name} partition missing classes: "
            f"{set(CLASS_IDS) - present_classes}"
        )

train_idx = split_to_indices["train"]
val_idx = split_to_indices["validation"]

train_ids = set(groups[train_idx])
val_ids = set(groups[val_idx])
reserved_test_ids = set(groups[split_to_indices["test"]])

if train_ids & val_ids:
    raise RuntimeError("Field leakage between training and validation.")

if train_ids & reserved_test_ids or val_ids & reserved_test_ids:
    raise RuntimeError("Reserved test fields overlap development partitions.")

print("\nSplit verification passed.")
print("Training fields:", len(train_idx))
print("Validation fields:", len(val_idx))
print("Reserved RF-04 test fields:", len(reserved_test_ids))
print("Training/validation field overlap: 0")
print("The reserved test partition will NOT be evaluated in RF-05.")


# ============================================================
# DEFINE FAIR FEATURE CONFIGURATIONS
# ============================================================

# Original RF-04 groups.
global_features = [
    name for name in reference_names
    if name.split("_")[0] in BANDS
]

seasonal_features = [
    name for name in reference_names
    if name.startswith(("winter_", "spring_", "summer_", "autumn_"))
]

vegetation_features = [
    name for name in reference_names
    if name.startswith(("NDVI_", "NDMI_", "NDRE_"))
    and name.split("_")[-1] in {"mean", "std", "min", "max"}
]

original_temporal_features = [
    name for name in reference_names
    if name in {
        "NDVI_slope_per_day",
        "NDMI_slope_per_day",
        "NDRE_slope_per_day",
        "NDVI_peak_day_of_year",
    }
]
coverage_features = [
    "observation_count",
    "date_span_days",
    "average_observation_gap_days",
]

baseline_99 = (
    global_features
    + seasonal_features
    + vegetation_features
    + original_temporal_features
    + coverage_features
)

if len(baseline_99) != 99:
    raise RuntimeError(
        f"RF-04 baseline should contain 99 features; got {len(baseline_99)}"
    )

elapsed_slope_features = [
    f"{index_name}_elapsed_slope_per_day"
    for index_name in ("NDVI", "NDMI", "NDRE")
]

peak_features = [
    feature_name
    for index_name in ("NDVI", "NDMI", "NDRE")
    for feature_name in (
        f"{index_name}_peak_value",
        f"{index_name}_peak_elapsed_day",
    )
]

dynamics_features = [
    feature_name
    for index_name in ("NDVI", "NDMI", "NDRE")
    for feature_name in (
        f"{index_name}_growth_range",
        f"{index_name}_first_to_last_change",
    )
]


# ============================================================
# RF-06 EXPERIMENT CONFIGURATIONS
# Compare class weighting and temporal feature groups.
# ============================================================

feature_configurations = {
    # 105 features: baseline + peak features
    "RF-06A_105_no_class_weight": (
        baseline_99 + peak_features
    ),

    "RF-06B_105_balanced": (
        baseline_99 + peak_features
    ),

    "RF-06C_105_balanced_subsample": (
        baseline_99 + peak_features
    ),

    # 111 features: add dynamics features
    "RF-06D_111_balanced": (
        baseline_99
        + peak_features
        + dynamics_features
    ),

    # 114 features: add elapsed-time slope features
    "RF-06E_114_balanced": (
        baseline_99
        + peak_features
        + dynamics_features
        + elapsed_slope_features
    ),
}

# Class-weight strategy for each experiment
class_weight_configurations = {
    "RF-06A_105_no_class_weight": None,
    "RF-06B_105_balanced": "balanced",
    "RF-06C_105_balanced_subsample": "balanced_subsample",
    "RF-06D_111_balanced": "balanced",
    "RF-06E_114_balanced": "balanced",
}

# Verify expected feature counts
expected_feature_counts = {
    "RF-06A_105_no_class_weight": 105,
    "RF-06B_105_balanced": 105,
    "RF-06C_105_balanced_subsample": 105,
    "RF-06D_111_balanced": 111,
    "RF-06E_114_balanced": 114,
}

actual_counts = {
    name: len(features)
    for name, features in feature_configurations.items()
}

if actual_counts != expected_feature_counts:
    raise ValueError(
        f"RF-06 feature count mismatch. "
        f"Expected: {expected_feature_counts}; "
        f"Actual: {actual_counts}"
    )

print("\nRF-06 experiment configurations:")
for name, features in feature_configurations.items():
    print(
        f"{name}: "
        f"{len(features)} features, "
        f"class_weight={class_weight_configurations[name]}"
    )


expected_counts = [105, 105, 105, 111, 114]

actual_counts = [
    len(features)
    for features in feature_configurations.values()
]

if actual_counts != expected_counts:
    raise RuntimeError(
        f"Unexpected RF-06 feature counts: {actual_counts}"
    )

for experiment_name, selected_features in feature_configurations.items():
    if len(selected_features) != len(set(selected_features)):
        raise RuntimeError(
            f"Duplicate features in configuration: {experiment_name}"
        )

    missing_features = set(selected_features) - set(reference_names)
    if missing_features:
        raise RuntimeError(
            f"Missing features in {experiment_name}: {missing_features}"
        )

print("\nFeature configurations:")
for name, features in feature_configurations.items():
    print(f"{name}: {len(features)} features")


# ============================================================

# ============================================================
# RF-06: TRAIN ON TRAIN; SELECT USING VALIDATION MACRO F1
# ============================================================

y_train = y[train_idx]
y_val = y[val_idx]

validation_results = []
validation_predictions = {}

print("\nStarting RF-06 validation experiments...")

for experiment_name, selected_features in feature_configurations.items():

    selected_class_weight = class_weight_configurations[experiment_name]

    feature_indices = [
        reference_names.index(name)
        for name in selected_features
    ]

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        class_weight=selected_class_weight,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )

    fit_start = time.time()

    model.fit(
        X[train_idx][:, feature_indices],
        y_train,
    )

    validation_pred = model.predict(
        X[val_idx][:, feature_indices]
    )

    elapsed_seconds = time.time() - fit_start

    macro_f1 = float(
        f1_score(
            y_val,
            validation_pred,
            labels=CLASS_IDS,
            average="macro",
            zero_division=0,
        )
    )

    result = {
        "experiment": experiment_name,
        "feature_count": len(selected_features),
        "class_weight": selected_class_weight,
        "validation_accuracy": float(
            accuracy_score(y_val, validation_pred)
        ),
        "validation_macro_f1": macro_f1,
        "validation_weighted_f1": float(
            f1_score(
                y_val,
                validation_pred,
                labels=CLASS_IDS,
                average="weighted",
                zero_division=0,
            )
        ),
        "fit_and_validation_seconds": float(elapsed_seconds),
    }

    validation_results.append(result)
    validation_predictions[experiment_name] = validation_pred.copy()

    print(
        f"{experiment_name}: "
        f"features={len(selected_features)}, "
        f"class_weight={selected_class_weight}, "
        f"accuracy={result['validation_accuracy']:.5f}, "
        f"macro_f1={result['validation_macro_f1']:.5f}, "
        f"weighted_f1={result['validation_weighted_f1']:.5f}, "
        f"time={elapsed_seconds / 60.0:.1f} min"
    )

    del model, validation_pred
    gc.collect()


validation_df = pd.DataFrame(validation_results).sort_values(
    ["validation_macro_f1", "validation_accuracy"],
    ascending=False,
).reset_index(drop=True)

selected_experiment = str(validation_df.iloc[0]["experiment"])
selected_features = feature_configurations[selected_experiment]
selected_class_weight = class_weight_configurations[selected_experiment]

selected_feature_indices = [
    reference_names.index(name)
    for name in selected_features
]

print("\nSelected RF-06 configuration using validation Macro F1:")
print(selected_experiment)
print("Selected feature count:", len(selected_features))
print("Selected class weight:", selected_class_weight)


# ============================================================
# FINAL DEVELOPMENT MODEL: REFIT ON TRAIN + VALIDATION
# RESERVED TEST PARTITION IS NOT EVALUATED
# ============================================================

train_val_idx = np.concatenate([train_idx, val_idx])

final_model = RandomForestClassifier(
    n_estimators=N_ESTIMATORS,
    max_depth=MAX_DEPTH,
    min_samples_leaf=MIN_SAMPLES_LEAF,
    class_weight=selected_class_weight,
    random_state=RANDOM_STATE,
    n_jobs=N_JOBS,
)

print("\nRefitting selected RF-06 model on training + validation...")
refit_start = time.time()

final_model.fit(
    X[train_val_idx][:, selected_feature_indices],
    y[train_val_idx],
)

refit_seconds = time.time() - refit_start

final_model.fit(
    X[train_val_idx][:, selected_feature_indices],
    y[train_val_idx],
)

refit_seconds = time.time() - refit_start

# Save the selected configuration's validation predictions/report.
# These predictions come from the model trained on training data,
# before the final train+validation refit.
selected_validation_pred = validation_predictions[selected_experiment]

validation_report = classification_report(
    y_val,
    selected_validation_pred,
    labels=CLASS_IDS,
    target_names=[CLASS_NAMES[class_id] for class_id in CLASS_IDS],
    output_dict=True,
    zero_division=0,
)

validation_report_df = pd.DataFrame(validation_report).transpose()

validation_cm = confusion_matrix(
    y_val,
    selected_validation_pred,
    labels=CLASS_IDS,
)

validation_cm_df = pd.DataFrame(
    validation_cm,
    index=[CLASS_NAMES[class_id] for class_id in CLASS_IDS],
    columns=[CLASS_NAMES[class_id] for class_id in CLASS_IDS],
)

validation_predictions_df = pd.DataFrame({
    "field_id": groups[val_idx],
    "actual_class_id": y_val,
    "predicted_class_id": selected_validation_pred,
    "actual_class": [
        CLASS_NAMES[int(value)] for value in y_val
    ],
    "predicted_class": [
        CLASS_NAMES[int(value)] for value in selected_validation_pred
    ],
})

feature_importance_df = pd.DataFrame({
    "feature": selected_features,
    "impurity_importance": final_model.feature_importances_,
}).sort_values(
    "impurity_importance",
    ascending=False,
).reset_index(drop=True)

# Save a model bundle with its feature ordering and class mapping.
# ============================================================

# ============================================================
# RF-06 MODEL BUNDLE
# ============================================================

model_bundle = {
    "model": final_model,
    "selected_experiment": selected_experiment,
    "selected_features": list(selected_features),
    "selected_feature_indices": list(selected_feature_indices),
    "selected_class_weight": selected_class_weight,
    "feature_order": list(reference_names),
    "class_ids": list(CLASS_IDS),
    "class_names": dict(CLASS_NAMES),
    "region": REGION,
    "year": YEAR,
    "level": LEVEL,
    "experiment": "RF-06 class-weight and temporal feature comparison",
}


# ============================================================
# SAVE RF-06 REPORTS AND MODEL
# ============================================================

print("\nSaving RF-06 outputs...")

validation_df.to_csv(OUTPUTS[1], index=False)
validation_report_df.to_csv(OUTPUTS[2])
validation_cm_df.to_csv(OUTPUTS[3])
validation_predictions_df.to_csv(OUTPUTS[4], index=False)
feature_importance_df.to_csv(OUTPUTS[5], index=False)

joblib.dump(model_bundle, OUTPUTS[0], compress=3)


# ============================================================
# RF-06 EXPERIMENT METADATA
# ============================================================

metadata = {
    "experiment": "RF-06 class-weight and temporal feature comparison",
    "dataset": "BreizhCrops",
    "region": REGION,
    "year": YEAR,
    "level": LEVEL,
    "source": "Original Sentinel-2 HDF5 observations",

    "class_ids": list(CLASS_IDS),
    "class_names": dict(CLASS_NAMES),

    "record_count": int(len(X)),
    "feature_count_full": int(X.shape[1]),

    "partition_counts": {
        "train": int(len(train_idx)),
        "validation": int(len(val_idx)),
        "reserved_test_not_evaluated": int(len(reserved_test_ids)),
    },

    "feature_configurations": {
        name: {
            "feature_count": int(len(features)),
            "class_weight": class_weight_configurations[name],
        }
        for name, features in feature_configurations.items()
    },

    "selection_metric": "validation_macro_f1",
    "selected_experiment": selected_experiment,
    "selected_feature_count": int(len(selected_features)),
    "selected_features": list(selected_features),
    "selected_class_weight": selected_class_weight,

    "validation_results": validation_results,

    "final_fit_records": int(len(train_val_idx)),
    "final_refit_seconds": float(refit_seconds),

    "test_evaluated": False,

    "methodology_notes": [
        "RF-06A uses 105 features without class weighting.",
        "RF-06B uses the same 105 features with balanced class weights.",
        "RF-06C uses the same 105 features with balanced_subsample class weights.",
        "RF-06D uses 111 features with balanced class weights.",
        "RF-06E uses 114 features with balanced class weights.",
        "Experiments are selected using validation Macro F1.",
        "The selected model is refitted on training plus validation.",
        "The RF-04 reserved test partition is not evaluated.",
        "RF-05 outputs are stored separately and are not modified.",
        "Impurity-based feature importance is descriptive, not causal.",
    ],

    "model_parameters": {
        "type": "RandomForestClassifier",
        "n_estimators": N_ESTIMATORS,
        "max_depth": MAX_DEPTH,
        "min_samples_leaf": MIN_SAMPLES_LEAF,
        "selected_class_weight": selected_class_weight,
        "random_state": RANDOM_STATE,
        "n_jobs": N_JOBS,
    },

    "outputs": [str(path) for path in OUTPUTS],
}


with open(OUTPUTS[6], "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)


# ============================================================
# RF-06 COMPLETION SUMMARY
# ============================================================

print("\n" + "=" * 68)
print("RF-06 DEVELOPMENT EXPERIMENT COMPLETED")
print("=" * 68)

print("\nValidation experiment comparison:")
print(validation_df.to_string(index=False))

print("\nSelected configuration:", selected_experiment)
print("Selected features:", len(selected_features))
print("Selected class weight:", selected_class_weight)

print(f"\nFinal refit time: {refit_seconds / 60.0:.1f} minutes")

print("\nNo test evaluation was performed.")
print("The reserved RF-04 test partition remains untouched.")

print("\nSaved RF-06 model:", OUTPUTS[0])
print("Saved RF-06 reports in:", REPORT_DIR)

print("\nRF-01, RF-02, RF-03, RF-04 and RF-05 outputs were not modified.")
print("=" * 68)
