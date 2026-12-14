
from pathlib import Path
import gc
import json
import time

import h5py
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

# ============================================================
# RF06 EXTERNAL REGION EVALUATION: FRH01 -> FRH02
# No training. No model modification.
# Processes fields in batches.
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "data/raw/breizhcrops_official/2017/L2A"
H5_PATH = DATA_DIR / "frh02.h5"
INDEX_PATH = DATA_DIR / "frh02.csv"

MODEL_PATH = PROJECT_DIR / "models/rf06/rf06_selected_model.joblib"

REPORT_DIR = PROJECT_DIR / "reports/frh02_external_evaluation"

PARTIAL_PATH = REPORT_DIR / "frh02_predictions_partial.csv"
PREDICTIONS_PATH = REPORT_DIR / "frh02_external_predictions.csv"
REPORT_PATH = REPORT_DIR / "frh02_classification_report.csv"
CM_PATH = REPORT_DIR / "frh02_confusion_matrix.csv"
SUMMARY_PATH = REPORT_DIR / "frh02_external_summary.json"
FAILURES_PATH = REPORT_DIR / "frh02_failed_fields.csv"

REGION = "frh02"
YEAR = 2017
LEVEL = "L2A"
BATCH_SIZE = 1000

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

for path in [H5_PATH, INDEX_PATH, MODEL_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

REPORT_DIR.mkdir(parents=True, exist_ok=True)

for path in [
    PARTIAL_PATH,
    PREDICTIONS_PATH,
    REPORT_PATH,
    CM_PATH,
    SUMMARY_PATH,
    FAILURES_PATH,
]:
    if path.exists():
        raise FileExistsError(
            f"Output already exists; nothing overwritten: {path}"
        )


# ============================================================
# EXACT RF06 FEATURE EXTRACTION
# 114 features in original RF06 order.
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


def extract_features_rf06(raw):

    if raw.ndim != 2 or raw.shape[1] != 14:
        raise ValueError(f"Unexpected field shape: {raw.shape}")

    raw = raw[np.isfinite(raw).all(axis=1)]

    if len(raw) < 2:
        raise ValueError("Fewer than two valid observations.")

    timestamps = raw[:, 0].astype(np.int64)
    dates = pd.to_datetime(timestamps, unit="ns", errors="coerce")

    valid_dates = ~dates.isna()
    raw = raw[valid_dates]
    dates = dates[valid_dates]

    if len(dates) < 2:
        raise ValueError("Fewer than two valid dates.")

    order = np.argsort(dates.asi8, kind="stable")
    dates = dates[order]
    raw = raw[order]

    spectra = raw[:, 1:11].astype(np.float64) * 1e-4

    features = {}
    names = []

    # Global spectral statistics: 40

    statistics = {
        "mean": np.mean(spectra, axis=0),
        "std": np.std(spectra, axis=0),
        "min": np.min(spectra, axis=0),
        "max": np.max(spectra, axis=0),
    }

    for stat_name, values in statistics.items():
        for i, band in enumerate(BANDS):
            name = f"{band}_{stat_name}"
            features[name] = float(values[i])
            names.append(name)

    # Seasonal means: 40

    months = dates.month.to_numpy()
    global_mean = np.mean(spectra, axis=0)

    for season, season_months in SEASONS.items():
        mask = np.isin(months, season_months)

        season_mean = (
            np.mean(spectra[mask], axis=0)
            if mask.any()
            else global_mean
        )

        for i, band in enumerate(BANDS):
            name = f"{season}_{band}_mean"
            features[name] = float(season_mean[i])
            names.append(name)

    # Vegetation-index statistics: 12

    indices = calculate_indices(spectra)

    for index_name, values in indices.items():
        valid_values = values[np.isfinite(values)]

        if len(valid_values) == 0:
            valid_values = np.array([0.0])

        stats = {
            "mean": np.mean(valid_values),
            "std": np.std(valid_values),
            "min": np.min(valid_values),
            "max": np.max(valid_values),
        }

        for stat_name, value in stats.items():
            name = f"{index_name}_{stat_name}"
            features[name] = float(value)
            names.append(name)

    # Day-of-year slopes: 3

    old_days = dates.day_of_year.to_numpy(dtype=np.float64)

    for index_name, values in indices.items():
        name = f"{index_name}_slope_per_day"
        features[name] = calculate_slope(old_days, values)
        names.append(name)

    # NDVI peak day: 1

    ndvi = indices["NDVI"]
    valid_ndvi = np.isfinite(ndvi)

    if valid_ndvi.any():
        positions = np.where(valid_ndvi)[0]
        peak_position = positions[np.argmax(ndvi[valid_ndvi])]
        peak_day = float(old_days[peak_position])
    else:
        peak_day = 0.0

    features["NDVI_peak_day_of_year"] = peak_day
    names.append("NDVI_peak_day_of_year")

    # Elapsed-day slopes: 3

    elapsed_days = (
        (dates - dates[0]).total_seconds().to_numpy(dtype=np.float64)
        / 86400.0
    )

    for index_name, values in indices.items():
        name = f"{index_name}_elapsed_slope_per_day"
        features[name] = calculate_slope(elapsed_days, values)
        names.append(name)

    # Peak value and timing: 6

    for index_name in ["NDVI", "NDMI", "NDRE"]:
        values = indices[index_name]
        valid = np.isfinite(values)

        if valid.any():
            positions = np.where(valid)[0]
            peak_position = positions[np.argmax(values[valid])]
            peak_value = float(values[peak_position])
            peak_elapsed = float(elapsed_days[peak_position])
        else:
            peak_value = 0.0
            peak_elapsed = 0.0

        value_name = f"{index_name}_peak_value"
        timing_name = f"{index_name}_peak_elapsed_day"

        features[value_name] = peak_value
        features[timing_name] = peak_elapsed
        names.extend([value_name, timing_name])

    # Vegetation dynamics: 6

    for index_name in ["NDVI", "NDMI", "NDRE"]:
        values = indices[index_name]
        positions = np.where(np.isfinite(values))[0]

        if len(positions) >= 2:
            chronological = values[positions]
            growth_range = float(
                np.max(chronological) - np.min(chronological)
            )
            change = float(
                chronological[-1] - chronological[0]
            )
        else:
            growth_range = 0.0
            change = 0.0

        range_name = f"{index_name}_growth_range"
        change_name = f"{index_name}_first_to_last_change"

        features[range_name] = growth_range
        features[change_name] = change
        names.extend([range_name, change_name])

    # Observation coverage: 3

    count = len(dates)
    span = float((dates[-1] - dates[0]).days)
    average_gap = span / (count - 1) if count > 1 else 0.0

    features["observation_count"] = float(count)
    features["date_span_days"] = span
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
        raise ValueError("Feature vector contains NaN or infinity.")

    return vector, names


# ============================================================
# LOAD AND VALIDATE RF06 MODEL
# ============================================================

print("\nLoading RF06 model...")

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]

if bundle["region"] != "frh01":
    raise ValueError("Expected an RF06 model trained on FRH01.")

if bundle["year"] != YEAR or bundle["level"] != LEVEL:
    raise ValueError("Model year or level does not match this evaluation.")

if list(bundle["class_ids"]) != CLASS_IDS:
    raise ValueError("RF06 class IDs do not match expected classes.")

selected_features = list(bundle["selected_features"])
selected_indices = list(bundle["selected_feature_indices"])
feature_order = list(bundle["feature_order"])

if len(feature_order) != 114:
    raise ValueError("Expected 114 original RF06 features.")

if len(selected_features) != 105:
    raise ValueError("Expected 105 selected RF06 features.")

if [
    feature_order.index(name) for name in selected_features
] != selected_indices:
    raise ValueError("Saved feature names and indices do not match.")

if not np.array_equal(model.classes_, CLASS_IDS):
    raise ValueError("Model class encoding does not match RF06 classes.")

if model.n_features_in_ != 105:
    raise ValueError("Unexpected model input feature count.")

print("Experiment:", bundle["selected_experiment"])
print("Training region:", bundle["region"])
print("Selected features:", len(selected_features))
print("Classes:", bundle["class_names"])


# ============================================================
# LOAD FRH02 INDEX
# ============================================================

print("\nLoading FRH02 index...")

index = pd.read_csv(INDEX_PATH)

required = {
    "id", "classid", "classname", "path",
    "sequencelength", "region",
}

if not required.issubset(index.columns):
    raise ValueError(
        f"Missing index columns: {required - set(index.columns)}"
    )

if not (index["region"] == REGION).all():
    raise ValueError("Index contains an unexpected region.")

index["classid"] = index["classid"].astype(int)
index["id"] = index["id"].astype(np.int64)

index = index[
    index["classid"].isin(CLASS_IDS)
].copy().reset_index(drop=True)

if index.empty:
    raise ValueError("No eligible FRH02 fields found.")

if index["id"].duplicated().any():
    raise ValueError("Duplicate field IDs in FRH02 index.")

if set(index["classid"].unique()) != set(CLASS_IDS):
    raise ValueError("FRH02 does not contain all six RF06 classes.")

if not all(
    index.loc[index["classid"] == class_id, "classname"].eq(class_name).all()
    for class_id, class_name in CLASS_NAMES.items()
):
    raise ValueError("FRH02 class names do not match RF06 class IDs.")

print("FRH02 fields:", f"{len(index):,}")
print("\nClass distribution:")
print(index["classname"].value_counts().to_string())


# ============================================================
# BATCHED FEATURE EXTRACTION AND PREDICTION
# ============================================================

print("\nStarting FRH02 external evaluation...")
print("Batch size:", BATCH_SIZE)

failures = []
reference_names = None
processed = 0
successful = 0
started = time.time()

with h5py.File(H5_PATH, "r") as h5:

    for start in range(0, len(index), BATCH_SIZE):

        batch = index.iloc[start:start + BATCH_SIZE]

        X_batch = []
        y_batch = []
        id_batch = []

        for row in batch.itertuples(index=False):

            try:
                h5_path = str(row.path)

                if h5_path not in h5:
                    raise KeyError(f"HDF5 path not found: {h5_path}")

                vector, names = extract_features_rf06(h5[h5_path][:])

                if reference_names is None:
                    reference_names = names

                    if reference_names != feature_order:
                        raise RuntimeError(
                            "Extracted feature order differs from RF06."
                        )

                elif names != reference_names:
                    raise RuntimeError("Feature order changed.")

                X_batch.append(vector)
                y_batch.append(int(row.classid))
                id_batch.append(int(row.id))

            except Exception as exc:
                failures.append({
                    "field_id": int(row.id),
                    "class_id": int(row.classid),
                    "error": str(exc),
                })

        if X_batch:
            X = np.asarray(X_batch, dtype=np.float32)

            if X.shape[1] != 114:
                raise RuntimeError("Unexpected feature matrix shape.")

            X_selected = X[:, selected_indices]

            predictions = model.predict(X_selected)

            batch_output = pd.DataFrame({
                "field_id": id_batch,
                "actual_class_id": y_batch,
                "predicted_class_id": predictions.astype(int),
                "actual_class": [
                    CLASS_NAMES[value] for value in y_batch
                ],
                "predicted_class": [
                    CLASS_NAMES[int(value)] for value in predictions
                ],
                "correct": (
                    np.asarray(y_batch) == predictions
                ),
            })

            batch_output.to_csv(
                PARTIAL_PATH,
                mode="a",
                header=not PARTIAL_PATH.exists(),
                index=False,
            )

            successful += len(batch_output)

        processed += len(batch)

        elapsed = (time.time() - started) / 60

        print(
            f"Processed {processed:,}/{len(index):,} "
            f"| Successful: {successful:,} "
            f"| Failed: {len(failures):,} "
            f"| Elapsed: {elapsed:.1f} min"
        )

        del X_batch, y_batch, id_batch
        gc.collect()


# ============================================================
# FINAL METRICS
# ============================================================

if successful == 0:
    raise RuntimeError("No FRH02 fields were successfully evaluated.")

if not PARTIAL_PATH.exists():
    raise RuntimeError("Prediction output was not created.")

predictions_df = pd.read_csv(PARTIAL_PATH)

y_true = predictions_df["actual_class_id"].to_numpy(dtype=int)
y_pred = predictions_df["predicted_class_id"].to_numpy(dtype=int)

accuracy = float(accuracy_score(y_true, y_pred))

macro_f1 = float(
    f1_score(
        y_true, y_pred,
        labels=CLASS_IDS,
        average="macro",
        zero_division=0,
    )
)

weighted_f1 = float(
    f1_score(
        y_true, y_pred,
        labels=CLASS_IDS,
        average="weighted",
        zero_division=0,
    )
)

report = classification_report(
    y_true,
    y_pred,
    labels=CLASS_IDS,
    target_names=[CLASS_NAMES[i] for i in CLASS_IDS],
    output_dict=True,
    zero_division=0,
)

report_df = pd.DataFrame(report).transpose()

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=CLASS_IDS,
)

cm_df = pd.DataFrame(
    cm,
    index=[CLASS_NAMES[i] for i in CLASS_IDS],
    columns=[CLASS_NAMES[i] for i in CLASS_IDS],
)

# Move completed predictions to their final filename.
PARTIAL_PATH.replace(PREDICTIONS_PATH)

report_df.to_csv(REPORT_PATH)
cm_df.to_csv(CM_PATH)

failures_df = pd.DataFrame(
    failures,
    columns=["field_id", "class_id", "error"],
)
failures_df.to_csv(FAILURES_PATH, index=False)

summary = {
    "experiment": "RF06 FRH02 external regional evaluation",
    "training_region": "frh01",
    "evaluation_region": REGION,
    "year": YEAR,
    "level": LEVEL,
    "model_experiment": bundle["selected_experiment"],
    "model_path": str(MODEL_PATH),
    "selected_feature_count": len(selected_features),
    "original_feature_count": len(feature_order),
    "batch_size": BATCH_SIZE,
    "requested_fields": int(len(index)),
    "successful_fields": int(successful),
    "failed_fields": int(len(failures)),
    "accuracy": accuracy,
    "macro_f1": macro_f1,
    "weighted_f1": weighted_f1,
    "class_ids": CLASS_IDS,
    "class_names": CLASS_NAMES,
    "methodology": [
        "Model trained on FRH01 and evaluated on FRH02.",
        "No model retraining or tuning was performed.",
        "Original RF06 feature extraction was reproduced.",
        "Saved 105-feature selection and ordering were verified.",
        "Only the six RF06 classes were evaluated.",
        "Failed fields were excluded from metrics and recorded separately.",
    ],
}

with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

print("\n" + "=" * 65)
print("RF06 FRH02 EXTERNAL EVALUATION COMPLETED")
print("=" * 65)
print("Requested fields:", f"{len(index):,}")
print("Successful fields:", f"{successful:,}")
print("Failed fields:", f"{len(failures):,}")
print(f"Accuracy: {accuracy:.4%}")
print(f"Macro F1: {macro_f1:.4%}")
print(f"Weighted F1: {weighted_f1:.4%}")

print("\nClassification report:")
print(report_df.to_string())

print("\nConfusion matrix:")
print(cm_df.to_string())

print("\nSaved reports:")
for path in [
    PREDICTIONS_PATH,
    REPORT_PATH,
    CM_PATH,
    SUMMARY_PATH,
    FAILURES_PATH,
]:
    print(path)

print("\nOriginal RF06 model was not modified.")
