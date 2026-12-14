
from pathlib import Path
from datetime import datetime
import argparse
import json

import h5py
import joblib
import numpy as np
import pandas as pd


# ============================================================
# RF-06 CROP PREDICTION PIPELINE
#
# Loads the existing trained RF-06 model.
# Extracts the exact 114 RF-06 features.
# Selects the saved 105 features.
# Predicts one crop class and its probabilities.
#
# No training. No model modification.
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DEFAULT_H5_PATH = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "breizhcrops_official"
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

OUTPUT_DIR = PROJECT_DIR / "reports" / "predictions"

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
# FEATURE EXTRACTION HELPERS
# Identical to RF-06 evaluation.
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
        np.sum(x_centered * y_centered)
        / denominator
    )


# ============================================================
# EXACT RF-06 FEATURE EXTRACTION
# Returns 114 features in original RF-06 order.
# ============================================================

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

            features[name] = float(
                values[band_idx]
            )

            names.append(name)

    # 2. Seasonal spectral means: 40 features

    months = dates.month.to_numpy()

    global_band_mean = np.mean(
        spectra,
        axis=0,
    )

    for season_name, season_months in SEASONS.items():

        mask = np.isin(
            months,
            season_months,
        )

        season_mean = (
            np.mean(spectra[mask], axis=0)
            if mask.any()
            else global_band_mean
        )

        for band_idx, band in enumerate(BANDS):

            name = f"{season_name}_{band}_mean"

            features[name] = float(
                season_mean[band_idx]
            )

            names.append(name)

    # 3. Vegetation-index statistics: 12 features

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

    # 4. Original day-of-year slopes: 3 features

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

    # 5. Original NDVI peak day: 1 feature

    ndvi = indices["NDVI"]

    valid_ndvi = np.isfinite(ndvi)

    if valid_ndvi.any():

        valid_positions = np.where(
            valid_ndvi
        )[0]

        peak_position = valid_positions[
            np.argmax(ndvi[valid_ndvi])
        ]

        peak_day_of_year = float(
            old_days[peak_position]
        )

    else:
        peak_day_of_year = 0.0

    features["NDVI_peak_day_of_year"] = (
        peak_day_of_year
    )

    names.append("NDVI_peak_day_of_year")

    # 6. Corrected elapsed-day slopes: 3 features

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

    # 7. Peak values and peak elapsed timing: 6 features

    for index_name in ["NDVI", "NDMI", "NDRE"]:

        values = indices[index_name]

        valid = np.isfinite(values)

        if valid.any():

            valid_positions = np.where(valid)[0]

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

    # 8. Vegetation dynamics: 6 features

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
        features[change_name] = first_to_last_change

        names.extend([
            range_name,
            change_name,
        ])

    # 9. Observation coverage: 3 features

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
# LOAD AND VALIDATE MODEL
# ============================================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"RF-06 model not found: {MODEL_PATH}"
        )

    print("\nLoading RF-06 model...")

    bundle = joblib.load(MODEL_PATH)

    required_keys = {
        "model",
        "selected_experiment",
        "selected_features",
        "selected_feature_indices",
        "feature_order",
        "class_ids",
        "class_names",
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
            "Expected 114 saved feature names."
        )

    if len(selected_features) != 105:
        raise ValueError(
            "Expected 105 selected features."
        )

    if len(selected_indices) != 105:
        raise ValueError(
            "Expected 105 selected feature indices."
        )

    recomputed_indices = [
        feature_order.index(name)
        for name in selected_features
    ]

    if recomputed_indices != selected_indices:
        raise ValueError(
            "Saved feature names and indices do not match."
        )

    if model.n_features_in_ != 105:
        raise ValueError(
            "Model does not expect 105 input features."
        )

    if list(bundle["class_ids"]) != list(CLASS_NAMES):
        raise ValueError(
            "Saved class IDs do not match expected classes."
        )

    if set(model.classes_) != set(CLASS_NAMES):
        raise ValueError(
            "Model classes do not match expected crop classes."
        )

    print("Model loaded successfully.")
    print("Experiment:", bundle["selected_experiment"])
    print("Total features:", len(feature_order))
    print("Selected features:", len(selected_features))

    return bundle


# ============================================================
# PREDICT ONE FIELD
# ============================================================

def predict_field(h5_path, field_path, bundle):

    if not h5_path.exists():
        raise FileNotFoundError(
            f"HDF5 file not found: {h5_path}"
        )

    print("\nReading field from HDF5...")
    print("Field path:", field_path)

    with h5py.File(h5_path, "r") as h5:

        if field_path not in h5:
            raise KeyError(
                f"Field path not found in HDF5: {field_path}"
            )

        raw = h5[field_path][:]

    print("Raw field shape:", raw.shape)

    print("\nExtracting RF-06 features...")

    feature_vector, extracted_names = (
        extract_features_rf06(raw)
    )

    saved_order = list(
        bundle["feature_order"]
    )

    if extracted_names != saved_order:
        raise RuntimeError(
            "Extracted feature order does not match RF-06."
        )

    X_all = feature_vector.reshape(1, -1)

    selected_indices = list(
        bundle["selected_feature_indices"]
    )

    X_selected = X_all[:, selected_indices]

    if X_selected.shape != (1, 105):
        raise RuntimeError(
            f"Unexpected model input shape: {X_selected.shape}"
        )

    print("Feature extraction successful.")
    print("Model input shape:", X_selected.shape)

    model = bundle["model"]

    print("\nPredicting crop class...")

    prediction = int(
        model.predict(X_selected)[0]
    )

    probabilities = model.predict_proba(
        X_selected
    )[0]

    probability_by_class = {
        int(class_id): float(probability)
        for class_id, probability
        in zip(model.classes_, probabilities)
    }

    predicted_name = CLASS_NAMES[prediction]

    confidence = probability_by_class[prediction]

    return {
        "field_path": field_path,
        "predicted_class_id": prediction,
        "predicted_crop": predicted_name,
        "prediction_confidence": confidence,
        "class_probabilities": probability_by_class,
        "observation_count": int(
            len(raw)
        ),
    }


# ============================================================
# SAVE PREDICTION
# ============================================================

def save_prediction(result):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_path = (
        OUTPUT_DIR
        / f"rf06_prediction_{timestamp}.csv"
    )

    row = {
        "field_path": result["field_path"],
        "predicted_class_id": result["predicted_class_id"],
        "predicted_crop": result["predicted_crop"],
        "prediction_confidence": result["prediction_confidence"],
        "observation_count": result["observation_count"],
    }

    for class_id, class_name in CLASS_NAMES.items():

        row[f"probability_{class_name}"] = (
            result["class_probabilities"][class_id]
        )

    pd.DataFrame([row]).to_csv(
        output_path,
        index=False,
    )

    return output_path


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Predict a crop using the saved RF-06 model."
    )

    parser.add_argument(
        "--field-path",
        required=True,
        help="HDF5 dataset path of the field to predict.",
    )

    parser.add_argument(
        "--h5-path",
        default=str(DEFAULT_H5_PATH),
        help="Path to the HDF5 file.",
    )

    args = parser.parse_args()

    h5_path = Path(args.h5_path)

    bundle = load_model()

    result = predict_field(
        h5_path=h5_path,
        field_path=args.field_path,
        bundle=bundle,
    )

    output_path = save_prediction(result)

    # Display results

    print("\n" + "=" * 65)
    print("CROPINTELLIGENCE — RF-06 PREDICTION")
    print("=" * 65)

    print("\nField:", result["field_path"])

    print(
        "\nPredicted crop:",
        result["predicted_crop"].upper(),
    )

    print(
        "Prediction confidence: "
        f"{result['prediction_confidence']:.2%}"
    )

    print("\nCLASS PROBABILITIES")

    for class_id, class_name in CLASS_NAMES.items():

        probability = (
            result["class_probabilities"][class_id]
        )

        print(
            f"{class_name:<22} {probability:.2%}"
        )

    print("\nPrediction saved:")
    print(output_path)

    print("\nNo model training was performed.")
    print("The original RF-06 model was not modified.")

    print("=" * 65)


if __name__ == "__main__":
    main()
