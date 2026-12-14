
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
# RF-08: BATCH CROP PREDICTION
#
# Uses the existing RF-06 model.
# Reuses exact RF-06 feature extraction.
# Predicts fields sequentially to conserve RAM.
# Saves results in batches of 500.
#
# No training. No model modification.
# No overwriting existing outputs.
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "breizhcrops_official"
)

H5_PATH = (
    DATA_DIR
    / "2017"
    / "L2A"
    / "frh01.h5"
)

MODEL_PATH = (
    PROJECT_DIR
    / "models"
    / "rf06"
    / "rf06_selected_model.joblib"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "reports"
    / "batch_predictions"
)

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

BATCH_SIZE = 500

# None means process all selected fields.
# For an initial test, set this to 100.
MAX_FIELDS = 100

# Set to None to predict all selected fields.
# Valid values: train, validation, test.
SPLIT_FILTER = None


# ============================================================
# FEATURE EXTRACTION HELPERS
# EXACT RF-06 IMPLEMENTATION
# ============================================================

def safe_ratio(numerator, denominator):

    result = np.full(
        numerator.shape,
        np.nan,
        dtype=np.float64,
    )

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
        "NDVI": safe_ratio(
            nir - red,
            nir + red,
        ),

        "NDMI": safe_ratio(
            nir - swir1,
            nir + swir1,
        ),

        "NDRE": safe_ratio(
            nir_narrow - red_edge,
            nir_narrow + red_edge,
        ),
    }


def calculate_slope(days, values):

    valid = np.isfinite(values)

    x = np.asarray(
        days,
        dtype=np.float64,
    )[valid]

    y = np.asarray(
        values,
        dtype=np.float64,
    )[valid]

    if len(x) < 2:
        return 0.0

    x_centered = x - np.mean(x)
    y_centered = y - np.mean(y)

    denominator = np.sum(
        x_centered ** 2
    )

    if denominator <= 0:
        return 0.0

    return float(
        np.sum(x_centered * y_centered)
        / denominator
    )


def extract_features_rf06(raw):

    if raw.ndim != 2 or raw.shape[1] != 14:
        raise ValueError(
            f"Unexpected HDF5 field shape: {raw.shape}"
        )

    valid_mask = np.isfinite(raw).all(axis=1)

    raw = raw[valid_mask]

    if len(raw) < 2:
        raise ValueError(
            "Fewer than two valid observations."
        )

    timestamps = raw[:, 0].astype(np.int64)

    dates = pd.to_datetime(
        timestamps,
        unit="ns",
        errors="coerce",
    )

    date_valid = ~dates.isna()

    raw = raw[date_valid]
    dates = dates[date_valid]

    if len(dates) < 2:
        raise ValueError(
            "Fewer than two valid acquisition dates."
        )

    order = np.argsort(
        dates.asi8,
        kind="stable",
    )

    dates = dates[order]
    raw = raw[order]

    spectra = (
        raw[:, 1:11].astype(np.float64) * 1e-4
    )

    features = {}
    names = []

    # 1. Global spectral statistics: 40

    statistics = {
        "mean": np.mean(spectra, axis=0),
        "std": np.std(spectra, axis=0),
        "min": np.min(spectra, axis=0),
        "max": np.max(spectra, axis=0),
    }

    for stat_name, values in statistics.items():

        for band_idx, band in enumerate([
            "B2", "B3", "B4", "B5", "B6",
            "B7", "B8", "B8A", "B11", "B12",
        ]):

            name = f"{band}_{stat_name}"

            features[name] = float(
                values[band_idx]
            )

            names.append(name)

    # 2. Seasonal means: 40

    seasons = {
        "winter": [12, 1, 2],
        "spring": [3, 4, 5],
        "summer": [6, 7, 8],
        "autumn": [9, 10, 11],
    }

    months = dates.month.to_numpy()

    global_band_mean = np.mean(
        spectra,
        axis=0,
    )

    for season_name, season_months in seasons.items():

        mask = np.isin(
            months,
            season_months,
        )

        season_mean = (
            np.mean(spectra[mask], axis=0)
            if mask.any()
            else global_band_mean
        )

        for band_idx, band in enumerate([
            "B2", "B3", "B4", "B5", "B6",
            "B7", "B8", "B8A", "B11", "B12",
        ]):

            name = f"{season_name}_{band}_mean"

            features[name] = float(
                season_mean[band_idx]
            )

            names.append(name)

    # 3. Vegetation indices: 12

    indices = calculate_indices(spectra)

    for index_name, values in indices.items():

        valid_values = values[
            np.isfinite(values)
        ]

        if len(valid_values) == 0:
            valid_values = np.array(
                [0.0],
                dtype=np.float64,
            )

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

    # 4. Day-of-year slopes: 3

    old_days = dates.day_of_year.to_numpy(
        dtype=np.float64
    )

    for index_name, values in indices.items():

        name = f"{index_name}_slope_per_day"

        features[name] = calculate_slope(
            old_days,
            values,
        )

        names.append(name)

    # 5. NDVI peak day: 1

    ndvi = indices["NDVI"]

    valid_ndvi = np.isfinite(ndvi)

    if valid_ndvi.any():

        valid_positions = np.where(
            valid_ndvi
        )[0]

        peak_position = valid_positions[
            np.argmax(ndvi[valid_ndvi])
        ]

        peak_day = float(
            old_days[peak_position]
        )

    else:
        peak_day = 0.0

    features["NDVI_peak_day_of_year"] = peak_day

    names.append("NDVI_peak_day_of_year")

    # 6. Elapsed-day slopes: 3

    elapsed_days = (
        (dates - dates[0])
        .total_seconds()
        .to_numpy(dtype=np.float64)
        / 86400.0
    )

    for index_name, values in indices.items():

        name = (
            f"{index_name}_elapsed_slope_per_day"
        )

        features[name] = calculate_slope(
            elapsed_days,
            values,
        )

        names.append(name)

    # 7. Peak values and timing: 6

    for index_name in ["NDVI", "NDMI", "NDRE"]:

        values = indices[index_name]

        valid = np.isfinite(values)

        if valid.any():

            valid_positions = np.where(
                valid
            )[0]

            peak_position = valid_positions[
                np.argmax(values[valid])
            ]

            peak_value = float(
                values[peak_position]
            )

            peak_elapsed_day = float(
                elapsed_days[peak_position]
            )

        else:
            peak_value = 0.0
            peak_elapsed_day = 0.0

        value_name = f"{index_name}_peak_value"

        timing_name = (
            f"{index_name}_peak_elapsed_day"
        )

        features[value_name] = peak_value
        features[timing_name] = peak_elapsed_day

        names.extend([
            value_name,
            timing_name,
        ])

    # 8. Vegetation dynamics: 6

    for index_name in ["NDVI", "NDMI", "NDRE"]:

        values = indices[index_name]

        valid_positions = np.where(
            np.isfinite(values)
        )[0]

        if len(valid_positions) >= 2:

            chronological_values = (
                values[valid_positions]
            )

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

        range_name = (
            f"{index_name}_growth_range"
        )

        change_name = (
            f"{index_name}_first_to_last_change"
        )

        features[range_name] = growth_range

        features[change_name] = (
            first_to_last_change
        )

        names.extend([
            range_name,
            change_name,
        ])

    # 9. Observation coverage: 3

    observation_count = len(dates)

    date_span = float(
        (dates[-1] - dates[0]).days
    )

    average_gap = (
        date_span / (observation_count - 1)
        if observation_count > 1
        else 0.0
    )

    features["observation_count"] = float(
        observation_count
    )

    features["date_span_days"] = date_span

    features["average_observation_gap_days"] = (
        float(average_gap)
    )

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
        raise ValueError(
            "Feature vector contains NaN or infinity."
        )

    return vector, names


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print("\nLoading RF-06 model...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    bundle = joblib.load(MODEL_PATH)

    required_keys = {
        "model",
        "selected_experiment",
        "selected_features",
        "selected_feature_indices",
        "feature_order",
        "class_ids",
    }

    missing = required_keys - set(bundle)

    if missing:
        raise ValueError(
            f"Model bundle missing keys: {missing}"
        )

    model = bundle["model"]

    feature_order = list(
        bundle["feature_order"]
    )

    selected_features = list(
        bundle["selected_features"]
    )

    selected_indices = list(
        bundle["selected_feature_indices"]
    )

    if len(feature_order) != 114:
        raise ValueError(
            "Expected 114 RF-06 features."
        )

    if len(selected_features) != 105:
        raise ValueError(
            "Expected 105 selected features."
        )

    recomputed_indices = [
        feature_order.index(name)
        for name in selected_features
    ]

    if recomputed_indices != selected_indices:
        raise ValueError(
            "Saved feature indices do not match."
        )

    if model.n_features_in_ != 105:
        raise ValueError(
            "Model expects a different feature count."
        )

    if list(bundle["class_ids"]) != CLASS_IDS:
        raise ValueError(
            "Model class IDs do not match."
        )

    if set(model.classes_) != set(CLASS_IDS):
        raise ValueError(
            "Classifier classes do not match."
        )

    print("Model loaded successfully.")
    print("Experiment:", bundle["selected_experiment"])
    print("Selected features:", len(selected_features))

    return bundle


# ============================================================
# LOAD DATASET INDEX
# ============================================================

def load_dataset_index():

    print("\nLoading BreizhCrops dataset index...")

    dataset = bzh.BreizhCrops(
        region=REGION,
        root=str(DATA_DIR),
        year=YEAR,
        level=LEVEL,
        verbose=False,
        preload_ram=False,
    )

    index = pd.read_csv(
        dataset.indexfile
    )

    required = {
        "id",
        "classid",
        "path",
    }

    if not required.issubset(index.columns):
        raise ValueError(
            f"Missing columns: {required - set(index.columns)}"
        )

    index["classid"] = index["classid"].astype(int)
    index["id"] = index["id"].astype(np.int64)

    index = index[
        index["classid"].isin(CLASS_IDS)
    ].copy()

    index = index.reset_index(drop=True)

    if SPLIT_FILTER is not None:

        split_path = (
            PROJECT_DIR
            / "reports"
            / "rf04"
            / "rf04_split_manifest.csv"
        )

        if not split_path.exists():
            raise FileNotFoundError(
                f"Split manifest not found: {split_path}"
            )

        manifest = pd.read_csv(split_path)

        manifest["field_id"] = (
            manifest["field_id"].astype(np.int64)
        )

        index = index.merge(
            manifest[
                ["field_id", "split"]
            ],
            left_on="id",
            right_on="field_id",
            how="inner",
            validate="one_to_one",
        )

        index = index[
            index["split"] == SPLIT_FILTER
        ].copy()

    index = index.reset_index(drop=True)

    if MAX_FIELDS is not None:
        index = index.head(MAX_FIELDS).copy()

    if index.empty:
        raise ValueError(
            "No fields available for prediction."
        )

    if index["id"].duplicated().any():
        raise ValueError(
            "Duplicate field IDs found."
        )

    print("Fields selected:", len(index))

    return index


# ============================================================
# MAIN BATCH PREDICTION
# ============================================================

def main():

    if not H5_PATH.exists():
        raise FileNotFoundError(
            f"HDF5 dataset not found: {H5_PATH}"
        )

    if OUTPUT_DIR.exists() and not OUTPUT_DIR.is_dir():
        raise NotADirectoryError(
            f"Output path is not a directory: {OUTPUT_DIR}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = time.strftime(
        "%Y%m%d_%H%M%S"
    )

    prediction_path = (
        OUTPUT_DIR
        / f"rf08_batch_predictions_{timestamp}.csv"
    )

    summary_path = (
        OUTPUT_DIR
        / f"rf08_batch_summary_{timestamp}.json"
    )

    if prediction_path.exists() or summary_path.exists():
        raise FileExistsError(
            "Output files already exist. Nothing overwritten."
        )

    bundle = load_model()

    model = bundle["model"]

    selected_indices = list(
        bundle["selected_feature_indices"]
    )

    saved_feature_order = list(
        bundle["feature_order"]
    )

    index = load_dataset_index()

    total_fields = len(index)

    print("\nOpening HDF5 dataset...")

    results = []
    error_records = []

    reference_names = None

    processed = 0
    failed = 0

    started = time.time()

    with h5py.File(H5_PATH, "r") as h5:

        for row_number, row in enumerate(
            index.itertuples(index=False),
            start=1,
        ):

            field_id = int(row.id)
            actual_class_id = int(row.classid)
            field_path = str(row.path)

            try:

                if field_path not in h5:
                    raise KeyError(
                        f"Field not found: {field_path}"
                    )

                raw = h5[field_path][:]

                vector, names = extract_features_rf06(
                    raw
                )

                if reference_names is None:
                    reference_names = names

                    if names != saved_feature_order:
                        raise RuntimeError(
                            "Feature order mismatch with RF-06."
                        )

                elif names != reference_names:
                    raise RuntimeError(
                        "Feature order changed between fields."
                    )

                X = vector[
                    selected_indices
                ].reshape(1, -1)

                prediction = int(
                    model.predict(X)[0]
                )

                probabilities = model.predict_proba(X)[0]

                probability_map = {
                    int(class_id): float(probability)
                    for class_id, probability
                    in zip(model.classes_, probabilities)
                }

                result = {
                    "field_id": field_id,
                    "field_path": field_path,

                    "actual_class_id": actual_class_id,
                    "actual_class": CLASS_NAMES[actual_class_id],

                    "predicted_class_id": prediction,
                    "predicted_class": CLASS_NAMES[prediction],

                    "correct": bool(
                        prediction == actual_class_id
                    ),

                    "prediction_confidence": (
                        probability_map[prediction]
                    ),

                    "observation_count": int(
                        len(raw)
                    ),
                }

                for class_id, class_name in CLASS_NAMES.items():

                    result[
                        f"probability_{class_name}"
                    ] = probability_map[class_id]

                results.append(result)

                processed += 1

            except Exception as error:

                failed += 1

                error_records.append({
                    "field_id": field_id,
                    "field_path": field_path,
                    "error": str(error),
                })

            finally:

                if row_number % BATCH_SIZE == 0:

                    elapsed = (
                        time.time() - started
                    ) / 60.0

                    print(
                        f"Processed {row_number:,}/{total_fields:,} "
                        f"| Successful: {processed:,} "
                        f"| Failed: {failed:,} "
                        f"| Elapsed: {elapsed:.1f} min"
                    )

                    gc.collect()

    # Save prediction records

    print("\nSaving batch prediction report...")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        prediction_path,
        index=False,
    )

    # Save failed-field records if any

    error_path = None

    if error_records:

        error_path = (
            OUTPUT_DIR
            / f"rf08_batch_errors_{timestamp}.csv"
        )

        pd.DataFrame(error_records).to_csv(
            error_path,
            index=False,
        )

    # ========================================================
    # METRICS
    # ========================================================

    if len(results_df) > 0:

        y_true = results_df[
            "actual_class_id"
        ].to_numpy()

        y_pred = results_df[
            "predicted_class_id"
        ].to_numpy()

        accuracy = float(
            accuracy_score(y_true, y_pred)
        )

        macro_f1 = float(
            f1_score(
                y_true,
                y_pred,
                labels=CLASS_IDS,
                average="macro",
                zero_division=0,
            )
        )

        weighted_f1 = float(
            f1_score(
                y_true,
                y_pred,
                labels=CLASS_IDS,
                average="weighted",
                zero_division=0,
            )
        )

        report = classification_report(
            y_true,
            y_pred,
            labels=CLASS_IDS,
            target_names=[
                CLASS_NAMES[class_id]
                for class_id in CLASS_IDS
            ],
            output_dict=True,
            zero_division=0,
        )

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=CLASS_IDS,
        )

    else:

        accuracy = None
        macro_f1 = None
        weighted_f1 = None
        report = {}
        cm = None

    elapsed_seconds = (
        time.time() - started
    )

    summary = {
        "experiment": "RF-08 batch prediction",
        "model": str(MODEL_PATH),

        "dataset": "BreizhCrops",
        "region": REGION,
        "year": YEAR,
        "level": LEVEL,

        "selected_experiment": (
            bundle["selected_experiment"]
        ),

        "selected_feature_count": 105,

        "total_fields_requested": total_fields,
        "successful_predictions": processed,
        "failed_predictions": failed,

        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,

        "batch_size": BATCH_SIZE,
        "split_filter": SPLIT_FILTER,

        "elapsed_seconds": float(
            elapsed_seconds
        ),

        "prediction_file": str(
            prediction_path
        ),

        "error_file": (
            str(error_path)
            if error_path
            else None
        ),

        "methodology_notes": [
            "Existing RF-06 model was loaded without retraining.",
            "Exact RF-06 feature extraction and feature order were reused.",
            "Predictions were generated sequentially.",
            "No model tuning was performed.",
            "Actual labels are included only for dataset comparison.",
            "Metrics on these fields are descriptive and are not a new independent evaluation.",
        ],
    }

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 68)
    print("RF-08 BATCH PREDICTION COMPLETED")
    print("=" * 68)

    print("Requested fields:", total_fields)
    print("Successful predictions:", processed)
    print("Failed predictions:", failed)

    if accuracy is not None:

        print(f"\nAccuracy: {accuracy:.4%}")
        print(f"Macro F1: {macro_f1:.4%}")
        print(f"Weighted F1: {weighted_f1:.4%}")

        print("\nClass-wise report:")

        print(
            pd.DataFrame(report).transpose().to_string()
        )

    print("\nPrediction file:")
    print(prediction_path)

    print("\nSummary file:")
    print(summary_path)

    if error_path:
        print("\nFailed-field report:")
        print(error_path)

    print("\nRF-06 model was not modified.")
    print("No model training or tuning was performed.")

    print("=" * 68)


if __name__ == "__main__":
    main()
