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
# RF-04: VALIDATION-BASED FEATURE CONFIGURATION SELECTION
# This script preserves RF-03 feature extraction exactly.
# It uses the existing RF-04 split manifest and never writes
# to RF-01, RF-02, or RF-03 output paths.
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "raw" / "breizhcrops_official"
H5_PATH = DATA_DIR / "2017" / "L2A" / "frh01.h5"

REPORT_DIR = PROJECT_DIR / "reports" / "rf04"
MODEL_DIR = PROJECT_DIR / "models" / "rf04"
SPLIT_PATH = REPORT_DIR / "rf04_split_manifest.csv"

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
BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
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
N_JOBS = 2  # Conservative for the 8 GB RAM / CPU-only environment.

OUTPUTS = [
    MODEL_DIR / "rf04_selected_model.joblib",
    REPORT_DIR / "rf04_validation_comparison.csv",
    REPORT_DIR / "rf04_test_summary.json",
    REPORT_DIR / "rf04_test_classification_report.csv",
    REPORT_DIR / "rf04_test_confusion_matrix.csv",
    REPORT_DIR / "rf04_test_feature_importance.csv",
    REPORT_DIR / "rf04_test_predictions.csv",
    REPORT_DIR / "rf04_experiment_metadata.json",
]
existing = [str(p) for p in OUTPUTS if p.exists()]
if existing:
    raise FileExistsError(
        "RF-04 output files already exist. Nothing was overwritten:\n"
        + "\n".join(existing)
    )

if not H5_PATH.exists():
    raise FileNotFoundError(f"HDF5 file not found: {H5_PATH}")
if not SPLIT_PATH.exists():
    raise FileNotFoundError(f"RF-04 split manifest not found: {SPLIT_PATH}")


def safe_ratio(numerator, denominator):
    result = np.full(numerator.shape, np.nan, dtype=np.float64)
    np.divide(
        numerator, denominator, out=result,
        where=np.abs(denominator) > 1e-8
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
        "NDRE": safe_ratio(nir_narrow - red_edge, nir_narrow + red_edge),
    }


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
    return float(np.sum(x_centered * y_centered) / denominator)


def extract_features(raw):
    # Deliberately mirrors RF-03 so that the feature definition is unchanged.
    if raw.ndim != 2 or raw.shape[1] != 14:
        raise ValueError(f"Unexpected HDF5 shape: {raw.shape}")

    valid_mask = np.isfinite(raw).all(axis=1)
    raw = raw[valid_mask]
    if len(raw) < 2:
        raise ValueError("Insufficient valid observations.")

    timestamps = raw[:, 0].astype(np.int64)
    dates = pd.to_datetime(timestamps, unit="ns", errors="coerce")
    date_valid = ~dates.isna()
    raw = raw[date_valid]
    dates = dates[date_valid]
    if len(dates) < 2:
        raise ValueError("Insufficient valid acquisition dates.")

    order = np.argsort(dates.asi8, kind="stable")
    dates = dates[order]
    raw = raw[order]
    spectra = raw[:, 1:11].astype(np.float64) * 1e-4

    features = {}
    names = []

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

    months = dates.month.to_numpy()
    global_band_mean = np.mean(spectra, axis=0)
    for season_name, season_months in SEASONS.items():
        mask = np.isin(months, season_months)
        season_mean = (
            np.mean(spectra[mask], axis=0) if mask.any()
            else global_band_mean
        )
        for band_idx, band in enumerate(BANDS):
            name = f"{season_name}_{band}_mean"
            features[name] = float(season_mean[band_idx])
            names.append(name)

    indices = calculate_indices(spectra)
    for index_name, values in indices.items():
        valid_values = values[np.isfinite(values)]
        if len(valid_values) == 0:
            valid_values = np.array([0.0])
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

    # Exact RF-03 temporal-slope definition retained for comparability.
    # A calendar-year wrap caveat is recorded in the metadata.
    days = dates.day_of_year.to_numpy().astype(np.float64)
    for index_name, values in indices.items():
        name = f"{index_name}_slope_per_day"
        features[name] = calculate_slope(days, values)
        names.append(name)

    ndvi = indices["NDVI"]
    valid_ndvi = np.isfinite(ndvi)
    if valid_ndvi.any():
        valid_positions = np.where(valid_ndvi)[0]
        peak_position = valid_positions[np.argmax(ndvi[valid_ndvi])]
        peak_day = float(days[peak_position])
    else:
        peak_day = 0.0
    features["NDVI_peak_day_of_year"] = peak_day
    names.append("NDVI_peak_day_of_year")

    observation_count = len(dates)
    date_span = float((dates[-1] - dates[0]).days)
    average_gap = (
        date_span / (observation_count - 1) if observation_count > 1 else 0.0
    )
    features["observation_count"] = float(observation_count)
    features["date_span_days"] = date_span
    features["average_observation_gap_days"] = float(average_gap)
    names.extend([
        "observation_count",
        "date_span_days",
        "average_observation_gap_days",
    ])

    vector = np.array([features[name] for name in names], dtype=np.float32)
    if not np.isfinite(vector).all():
        raise ValueError("Feature vector contains NaN or infinity.")
    return vector, names


print("\nLoading BreizhCrops index...")
dataset = bzh.BreizhCrops(
    region=REGION,
    root=str(DATA_DIR),
    year=YEAR,
    level=LEVEL,
    verbose=False,
    preload_ram=False,
)
index = pd.read_csv(dataset.indexfile)
required = {"id", "classid", "path"}
missing = required.difference(index.columns)
if missing:
    raise ValueError(f"Dataset index missing columns: {sorted(missing)}")

selected_index = index[
    index["classid"].astype(int).isin(CLASS_IDS)
].copy().reset_index(drop=True)

manifest = pd.read_csv(SPLIT_PATH)
manifest_required = {"field_id", "class_id", "split"}
if not manifest_required.issubset(manifest.columns):
    raise ValueError(
        f"Split manifest must contain {sorted(manifest_required)}"
    )
if manifest["field_id"].duplicated().any():
    raise ValueError("Duplicate field_id values in RF-04 split manifest.")
if set(manifest["split"].unique()) != {"train", "validation", "test"}:
    raise ValueError("Manifest must contain train, validation, and test.")

manifest = manifest.copy()
manifest["field_id"] = manifest["field_id"].astype(np.int64)
manifest["class_id"] = manifest["class_id"].astype(np.int64)

index_ids = selected_index["id"].to_numpy(dtype=np.int64)
manifest_ids = manifest["field_id"].to_numpy(dtype=np.int64)
if set(index_ids) != set(manifest_ids):
    missing_from_manifest = len(set(index_ids) - set(manifest_ids))
    extra_in_manifest = len(set(manifest_ids) - set(index_ids))
    raise ValueError(
        "Dataset index and manifest field IDs differ. "
        f"Missing from manifest={missing_from_manifest}; "
        f"extra in manifest={extra_in_manifest}"
    )

manifest_lookup = manifest.set_index("field_id")
manifest_labels = manifest_lookup.loc[index_ids, "class_id"].to_numpy()
index_labels = selected_index["classid"].to_numpy(dtype=np.int64)
if not np.array_equal(manifest_labels, index_labels):
    raise ValueError("Class labels do not match between index and manifest.")

split_labels = manifest_lookup.loc[index_ids, "split"].to_numpy()
print("Selected fields:", len(selected_index))
print("Partition counts:")
print(pd.Series(split_labels).value_counts().to_string())

print("\nExtracting the RF-03-compatible 99 features...")
X_rows = []
y_rows = []
groups = []
reference_names = None
started = time.time()

with h5py.File(H5_PATH, "r") as h5:
    for position, row in enumerate(
        selected_index.itertuples(index=False), start=1
    ):
        field_id = int(row.id)
        h5_path = str(row.path)
        if h5_path not in h5:
            raise KeyError(f"HDF5 field not found: {h5_path}")

        vector, names = extract_features(h5[h5_path][:])
        if reference_names is None:
            reference_names = names
        elif names != reference_names:
            raise RuntimeError("Feature names/order changed between fields.")

        X_rows.append(vector)
        y_rows.append(int(row.classid))
        groups.append(field_id)

        if position % 5000 == 0:
            elapsed = (time.time() - started) / 60
            print(f"Processed {position:,}/{len(selected_index):,} | {elapsed:.1f} min")

X = np.asarray(X_rows, dtype=np.float32)
y = np.asarray(y_rows, dtype=np.int64)
groups = np.asarray(groups, dtype=np.int64)
del X_rows, y_rows
gc.collect()

if X.shape != (len(selected_index), 99):
    raise RuntimeError(f"Expected ({len(selected_index)}, 99), got {X.shape}")
if not np.isfinite(X).all():
    raise ValueError("Feature matrix contains NaN or infinity.")
if len(np.unique(groups)) != len(groups):
    raise ValueError("Duplicate field IDs detected.")
if not np.array_equal(groups, index_ids):
    raise ValueError("Feature row ordering differs from selected index.")

split_to_indices = {
    name: np.flatnonzero(split_labels == name)
    for name in ("train", "validation", "test")
}
for name, idx in split_to_indices.items():
    if len(idx) == 0:
        raise ValueError(f"Empty {name} partition.")
    present = set(np.unique(y[idx]))
    if present != set(CLASS_IDS):
        raise ValueError(f"{name} partition missing classes: {set(CLASS_IDS)-present}")

train_ids = set(groups[split_to_indices["train"]])
val_ids = set(groups[split_to_indices["validation"]])
test_ids = set(groups[split_to_indices["test"]])
if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
    raise RuntimeError("Field leakage detected between partitions.")

# Same feature groups as RF-03.
global_features = [
    name for name in reference_names if name.split("_")[0] in BANDS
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
feature_configurations = {
    "RF-04A_global_40": global_features,
    "RF-04B_global_seasonal_80": global_features + seasonal_features,
    "RF-04C_global_vegetation_52": global_features + vegetation_features,
    "RF-04D_all_99": reference_names,
}
expected_counts = [40, 80, 52, 99]
if [len(v) for v in feature_configurations.values()] != expected_counts:
    raise RuntimeError("RF-04 feature group counts differ from expected values.")

train_idx = split_to_indices["train"]
val_idx = split_to_indices["validation"]
test_idx = split_to_indices["test"]

y_train = y[train_idx]
y_val = y[val_idx]
y_test = y[test_idx]

print("\nTraining configurations; validation is used for selection only...")
validation_results = []
for experiment, selected_names in feature_configurations.items():
    feature_idx = [reference_names.index(name) for name in selected_names]
    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )
    t0 = time.time()
    model.fit(X[train_idx][:, feature_idx], y_train)
    val_pred = model.predict(X[val_idx][:, feature_idx])
    elapsed = time.time() - t0

    result = {
        "experiment": experiment,
        "feature_count": len(selected_names),
        "validation_accuracy": float(accuracy_score(y_val, val_pred)),
        "validation_macro_f1": float(f1_score(
            y_val, val_pred, labels=CLASS_IDS,
            average="macro", zero_division=0
        )),
        "validation_weighted_f1": float(f1_score(
            y_val, val_pred, labels=CLASS_IDS,
            average="weighted", zero_division=0
        )),
        "fit_and_validation_seconds": float(elapsed),
    }
    validation_results.append(result)
    print(
        f"{experiment}: features={len(selected_names)}, "
        f"val_accuracy={result['validation_accuracy']:.5f}, "
        f"val_macro_f1={result['validation_macro_f1']:.5f}, "
        f"val_weighted_f1={result['validation_weighted_f1']:.5f}, "
        f"time={elapsed/60:.1f} min"
    )
    del model, val_pred
    gc.collect()

validation_df = pd.DataFrame(validation_results).sort_values(
    ["validation_macro_f1", "validation_accuracy"],
    ascending=False,
).reset_index(drop=True)

# Selection is based ONLY on validation macro-F1 (accuracy breaks ties).
selected_experiment = str(validation_df.iloc[0]["experiment"])
selected_names = feature_configurations[selected_experiment]
selected_feature_idx = [reference_names.index(n) for n in selected_names]
print("\nSelected using validation only:", selected_experiment)

# Refit selected configuration on train + validation, then evaluate test once.
train_val_idx = np.concatenate([train_idx, val_idx])
final_model = RandomForestClassifier(
    n_estimators=N_ESTIMATORS,
    max_depth=MAX_DEPTH,
    min_samples_leaf=MIN_SAMPLES_LEAF,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=N_JOBS,
)
print("\nRefitting selected model on train + validation...")
fit_start = time.time()
final_model.fit(X[train_val_idx][:, selected_feature_idx], y[train_val_idx])
refit_seconds = time.time() - fit_start

print("\nEvaluating the untouched test partition once...")
test_pred = final_model.predict(X[test_idx][:, selected_feature_idx])
test_accuracy = float(accuracy_score(y_test, test_pred))
test_macro_f1 = float(f1_score(
    y_test, test_pred, labels=CLASS_IDS,
    average="macro", zero_division=0
))
test_weighted_f1 = float(f1_score(
    y_test, test_pred, labels=CLASS_IDS,
    average="weighted", zero_division=0
))

report = classification_report(
    y_test,
    test_pred,
    labels=CLASS_IDS,
    target_names=[CLASS_NAMES[c] for c in CLASS_IDS],
    output_dict=True,
    zero_division=0,
)
report_df = pd.DataFrame(report).transpose()
cm = confusion_matrix(y_test, test_pred, labels=CLASS_IDS)
cm_df = pd.DataFrame(
    cm,
    index=[CLASS_NAMES[c] for c in CLASS_IDS],
    columns=[CLASS_NAMES[c] for c in CLASS_IDS],
)
importance_df = pd.DataFrame({
    "feature": selected_names,
    "importance": final_model.feature_importances_,
}).sort_values("importance", ascending=False)

predictions_df = pd.DataFrame({
    "field_id": groups[test_idx],
    "actual_class_id": y_test,
    "predicted_class_id": test_pred,
    "actual_class": [CLASS_NAMES[int(v)] for v in y_test],
    "predicted_class": [CLASS_NAMES[int(v)] for v in test_pred],
})

validation_df.to_csv(OUTPUTS[1], index=False)
joblib.dump(final_model, OUTPUTS[0], compress=3)
report_df.to_csv(OUTPUTS[3])
cm_df.to_csv(OUTPUTS[4])
importance_df.to_csv(OUTPUTS[5], index=False)
predictions_df.to_csv(OUTPUTS[6], index=False)

summary = {
    "experiment": "RF-04 validation-based feature configuration selection",
    "dataset": "BreizhCrops",
    "region": REGION,
    "year": YEAR,
    "level": LEVEL,
    "source": "Original HDF5 observations",
    "class_ids": CLASS_IDS,
    "class_names": CLASS_NAMES,
    "record_count": int(len(X)),
    "feature_count_full": int(X.shape[1]),
    "partition_counts": {
        name: int(len(idx)) for name, idx in split_to_indices.items()
    },
    "field_overlap": 0,
    "selection_metric": "validation_macro_f1",
    "selected_experiment": selected_experiment,
    "selected_feature_count": len(selected_names),
    "selected_features": list(selected_names),
    "validation_results": validation_results,
    "final_fit_records": int(len(train_val_idx)),
    "final_refit_seconds": float(refit_seconds),
    "test_metrics": {
        "accuracy": test_accuracy,
        "macro_f1": test_macro_f1,
        "weighted_f1": test_weighted_f1,
    },
    "model": {
        "type": "RandomForestClassifier",
        "n_estimators": N_ESTIMATORS,
        "max_depth": MAX_DEPTH,
        "min_samples_leaf": MIN_SAMPLES_LEAF,
        "class_weight": "balanced",
        "random_state": RANDOM_STATE,
        "n_jobs": N_JOBS,
    },
    "methodology_notes": [
        "Feature configuration selected using validation data only.",
        "Final model refitted on training plus validation partitions.",
        "Test partition evaluated once after model selection and refitting.",
        "Feature extraction and feature grouping mirror RF-03.",
        "RF-03 seasonal grouping (Dec/Jan/Feb as winter) is retained.",
        "RF-03 day-of-year slope calculation is retained for comparability; "
        "cross-calendar-year observations can make this slope imperfect.",
        "This experiment compares feature configurations, not hyperparameter tuning.",
    ],
}
with open(OUTPUTS[2], "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)
with open(OUTPUTS[7], "w", encoding="utf-8") as f:
    json.dump({
        "split_manifest": str(SPLIT_PATH),
        "feature_order": list(reference_names),
        "class_distribution": {
            name: {
                CLASS_NAMES[c]: int(np.sum(y[idx] == c))
                for c in CLASS_IDS
            }
            for name, idx in split_to_indices.items()
        },
        "test_evaluated_once": True,
        "outputs": [str(p) for p in OUTPUTS],
    }, f, indent=4)

print("\n" + "=" * 62)
print("RF-04 COMPLETED SUCCESSFULLY")
print("=" * 62)
print(validation_df.to_string(index=False))
print("\nSelected:", selected_experiment)
print(f"Test accuracy:    {test_accuracy:.5f}")
print(f"Test macro F1:    {test_macro_f1:.5f}")
print(f"Test weighted F1: {test_weighted_f1:.5f}")
print("\nSaved model:", OUTPUTS[0])
print("Saved reports in:", REPORT_DIR)
print("RF-01, RF-02, and RF-03 outputs were not modified.")
