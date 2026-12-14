
from pathlib import Path
import gc
import json
import time

import h5py
import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


# ============================================================
# RF-13: ERROR-CONDITIONED FEATURE ANALYSIS
#
# FRH02 external evaluation
# Compare correctly and incorrectly classified fields
# within each actual crop class.
#
# Does not retrain or modify RF06.
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_DIR / "data" / "raw" / "breizhcrops_official"
    / "2017" / "L2A"
)

MODEL_PATH = (
    PROJECT_DIR / "models" / "rf06"
    / "rf06_selected_model.joblib"
)

PREDICTIONS_PATH = (
    PROJECT_DIR / "reports"
    / "frh02_external_evaluation"
    / "frh02_external_predictions.csv"
)

REPORT_DIR = PROJECT_DIR / "reports" / "rf13"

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

SAMPLE_PER_GROUP = 500
RANDOM_STATE = 42
BATCH_SIZE = 100

OUTPUT_FEATURES = (
    REPORT_DIR / "rf13_sampled_feature_values.csv"
)

OUTPUT_ANALYSIS = (
    REPORT_DIR / "rf13_correct_vs_incorrect_analysis.csv"
)

OUTPUT_SUMMARY = (
    REPORT_DIR / "rf13_class_summary.csv"
)

OUTPUT_METADATA = (
    REPORT_DIR / "rf13_metadata.json"
)

OUTPUT_FILES = [
    OUTPUT_FEATURES,
    OUTPUT_ANALYSIS,
    OUTPUT_SUMMARY,
    OUTPUT_METADATA,
]


# ============================================================
# SAFETY CHECKS
# ============================================================

REPORT_DIR.mkdir(parents=True, exist_ok=True)

for output_path in OUTPUT_FILES:
    if output_path.exists():
        raise FileExistsError(
            f"Output already exists. Nothing overwritten:\n"
            f"{output_path}"
        )

for path in [
    MODEL_PATH,
    PREDICTIONS_PATH,
    DATA_DIR / "frh02.h5",
    DATA_DIR / "frh02.csv",
]:
    if not path.exists():
        raise FileNotFoundError(path)


# ============================================================
# FEATURE EXTRACTION HELPERS
# ============================================================

def safe_ratio(numerator, denominator):

    result = np.full(
        np.asarray(numerator).shape,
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

    days = np.asarray(days, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)

    valid = (
        np.isfinite(days)
        & np.isfinite(values)
    )

    x = days[valid]
    y = values[valid]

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


def extract_features_rf06(raw):

    if raw.ndim != 2 or raw.shape[1] != 14:
        raise ValueError(
            f"Unexpected field shape: {raw.shape}"
        )

    raw = raw[
        np.isfinite(raw).all(axis=1)
    ]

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

    valid_dates = ~dates.isna()

    raw = raw[valid_dates]
    dates = dates[valid_dates]

    if len(dates) < 2:
        raise ValueError(
            "Fewer than two valid dates."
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

    # NDVI peak day: 1

    ndvi = indices["NDVI"]
    valid_ndvi = np.isfinite(ndvi)

    if valid_ndvi.any():

        positions = np.where(valid_ndvi)[0]

        peak_position = positions[
            np.argmax(ndvi[valid_ndvi])
        ]

        peak_day = float(old_days[peak_position])

    else:
        peak_day = 0.0

    features["NDVI_peak_day_of_year"] = peak_day
    names.append("NDVI_peak_day_of_year")

    # Elapsed-day slopes: 3

    elapsed_days = (
        (dates - dates[0])
        .total_seconds()
        .to_numpy(dtype=np.float64)
        / 86400.0
    )

    for index_name, values in indices.items():

        name = f"{index_name}_elapsed_slope_per_day"

        features[name] = calculate_slope(
            elapsed_days,
            values,
        )

        names.append(name)

    # Peak value and timing: 6

    for index_name in ["NDVI", "NDMI", "NDRE"]:

        values = indices[index_name]
        valid = np.isfinite(values)

        if valid.any():

            positions = np.where(valid)[0]

            peak_position = positions[
                np.argmax(values[valid])
            ]

            peak_value = float(values[peak_position])
            peak_elapsed = float(
                elapsed_days[peak_position]
            )

        else:
            peak_value = 0.0
            peak_elapsed = 0.0

        value_name = f"{index_name}_peak_value"
        timing_name = f"{index_name}_peak_elapsed_day"

        features[value_name] = peak_value
        features[timing_name] = peak_elapsed

        names.extend([
            value_name,
            timing_name,
        ])

    # Vegetation dynamics: 6

    for index_name in ["NDVI", "NDMI", "NDRE"]:

        values = indices[index_name]

        positions = np.where(
            np.isfinite(values)
        )[0]

        if len(positions) >= 2:

            chronological = values[positions]

            growth_range = float(
                np.max(chronological)
                - np.min(chronological)
            )

            change = float(
                chronological[-1]
                - chronological[0]
            )

        else:
            growth_range = 0.0
            change = 0.0

        range_name = f"{index_name}_growth_range"

        change_name = (
            f"{index_name}_first_to_last_change"
        )

        features[range_name] = growth_range
        features[change_name] = change

        names.extend([
            range_name,
            change_name,
        ])

    # Observation coverage: 3

    count = len(dates)

    span = float(
        (dates[-1] - dates[0]).days
    )

    average_gap = (
        span / (count - 1)
        if count > 1
        else 0.0
    )

    features["observation_count"] = float(count)
    features["date_span_days"] = span
    features["average_observation_gap_days"] = float(
        average_gap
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
# FIELD-ID NORMALIZATION
# ============================================================

def normalize_id(value):

    text = str(value).strip()

    try:
        number = float(text)

        if np.isfinite(number) and number.is_integer():
            return str(int(number))

    except (TypeError, ValueError):
        pass

    return text


def normalize_correct(value):

    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    text = str(value).strip().lower()

    if text in ["true", "1", "yes"]:
        return True

    if text in ["false", "0", "no"]:
        return False

    raise ValueError(
        f"Unrecognized correctness value: {value}"
    )


# ============================================================
# LOAD MODEL AND SELECTED FEATURES
# ============================================================

print("\nLoading RF06 model bundle...")

bundle = joblib.load(MODEL_PATH)

selected_features = list(
    bundle["selected_features"]
)

feature_order = list(
    bundle["feature_order"]
)

if len(selected_features) != 105:
    raise ValueError(
        f"Expected 105 selected features, "
        f"found {len(selected_features)}."
    )

feature_lookup = {
    name: index
    for index, name in enumerate(feature_order)
}

missing_features = [
    name
    for name in selected_features
    if name not in feature_lookup
]

if missing_features:
    raise ValueError(
        f"Selected features missing from feature order: "
        f"{missing_features[:10]}"
    )

print("Selected features:", len(selected_features))
print("RF06 experiment:", bundle["experiment"])


# ============================================================
# LOAD PREDICTIONS AND INDEX
# ============================================================

print("\nLoading FRH02 predictions...")

predictions = pd.read_csv(PREDICTIONS_PATH)

required_prediction_columns = [
    "field_id",
    "actual_class_id",
    "actual_class",
    "correct",
]

for column in required_prediction_columns:
    if column not in predictions.columns:
        raise ValueError(
            f"Prediction file missing column: {column}"
        )

predictions["field_id"] = (
    predictions["field_id"].map(normalize_id)
)

predictions["actual_class_id"] = pd.to_numeric(
    predictions["actual_class_id"],
    errors="coerce",
)

predictions = predictions[
    predictions["actual_class_id"].isin(CLASS_IDS)
].copy()

predictions["actual_class_id"] = (
    predictions["actual_class_id"].astype(int)
)

predictions["correct"] = (
    predictions["correct"].map(normalize_correct)
)

if predictions["field_id"].duplicated().any():
    raise ValueError(
        "Duplicate field IDs found in predictions."
    )

print("Prediction records:", len(predictions))
print("Correct:", int(predictions["correct"].sum()))
print("Incorrect:", int((~predictions["correct"]).sum()))

print("\nLoading FRH02 index...")

index = pd.read_csv(DATA_DIR / "frh02.csv")

required_index_columns = [
    "id",
    "classid",
    "classname",
    "path",
]

for column in required_index_columns:
    if column not in index.columns:
        raise ValueError(
            f"FRH02 index missing column: {column}"
        )

index["field_id"] = index["id"].map(normalize_id)

if index["field_id"].duplicated().any():
    raise ValueError(
        "Duplicate field IDs found in FRH02 index."
    )

index["classid"] = pd.to_numeric(
    index["classid"],
    errors="coerce",
)

index = index[
    index["classid"].isin(CLASS_IDS)
].copy()

index["classid"] = index["classid"].astype(int)

# Join predictions with their HDF5 paths.
merged = predictions.merge(
    index[
        ["field_id", "classid", "classname", "path"]
    ],
    on="field_id",
    how="left",
    validate="one_to_one",
)

if merged["path"].isna().any():
    missing_count = int(merged["path"].isna().sum())

    raise ValueError(
        f"{missing_count} prediction fields "
        f"could not be mapped to HDF5 paths."
    )

if not (
    merged["actual_class_id"] == merged["classid"]
).all():
    raise ValueError(
        "Prediction actual class IDs do not match "
        "the FRH02 index."
    )

print("Successfully mapped fields:", len(merged))


# ============================================================
# SELECT CORRECT / INCORRECT SAMPLES
# ============================================================

print("\nSelecting error-conditioned samples...")

sample_groups = []

for class_id in CLASS_IDS:

    class_rows = merged[
        merged["actual_class_id"] == class_id
    ]

    for correct_value in [True, False]:

        group = class_rows[
            class_rows["correct"] == correct_value
        ]

        n = min(
            SAMPLE_PER_GROUP,
            len(group),
        )

        if n == 0:
            print(
                f"WARNING: {CLASS_NAMES[class_id]} | "
                f"correct={correct_value}: no fields."
            )
            continue

        sampled = group.sample(
            n=n,
            random_state=RANDOM_STATE,
        ).copy()

        sample_groups.append(sampled)

        label = (
            "correct"
            if correct_value
            else "incorrect"
        )

        print(
            f"{CLASS_NAMES[class_id]} | {label}: "
            f"{n:,} sampled from {len(group):,}"
        )

if not sample_groups:
    raise RuntimeError("No fields selected.")

sampled_fields = pd.concat(
    sample_groups,
    ignore_index=True,
)

print(
    "\nTotal selected fields:",
    len(sampled_fields),
)


# ============================================================
# EXTRACT SELECTED FEATURES FROM HDF5
# ============================================================

print("\nStarting RF-13 feature extraction...")

records = []
successful = 0
failed = 0
started = time.time()

with h5py.File(DATA_DIR / "frh02.h5", "r") as h5:

    for start in range(
        0,
        len(sampled_fields),
        BATCH_SIZE,
    ):

        batch = sampled_fields.iloc[
            start:start + BATCH_SIZE
        ]

        for row in batch.itertuples(index=False):

            try:

                raw = h5[str(row.path)][()]

                vector, names = extract_features_rf06(raw)

                if names != feature_order:
                    raise ValueError(
                        "Extracted feature order does not "
                        "match RF06 model feature order."
                    )

                selected_values = {
                    name: float(vector[feature_lookup[name]])
                    for name in selected_features
                }

                record = {
                    "field_id": str(row.field_id),
                    "actual_class_id": int(row.actual_class_id),
                    "actual_class": str(row.actual_class),
                    "correct": bool(row.correct),
                    "predicted_class": str(row.predicted_class),
                }

                record.update(selected_values)

                records.append(record)
                successful += 1

            except Exception as exc:

                failed += 1

                if failed <= 10:
                    print(
                        "FAILED:",
                        row.field_id,
                        str(exc)[:200],
                    )

        processed = min(
            start + BATCH_SIZE,
            len(sampled_fields),
        )

        elapsed = (
            time.time() - started
        ) / 60.0

        print(
            f"Processed {processed:,}/{len(sampled_fields):,} | "
            f"Success: {successful:,} | "
            f"Failed: {failed:,} | "
            f"Elapsed: {elapsed:.1f} min"
        )

        gc.collect()

if not records:
    raise RuntimeError(
        "No features successfully extracted."
    )

feature_df = pd.DataFrame(records)

# Verify all selected feature columns are present.
for name in selected_features:
    if name not in feature_df.columns:
        raise ValueError(
            f"Missing extracted selected feature: {name}"
        )

print("\nFeature extraction completed.")
print("Successful:", successful)
print("Failed:", failed)


# ============================================================
# CORRECT VS INCORRECT FEATURE ANALYSIS
# ============================================================

print("\nCalculating within-class feature differences...")

analysis_records = []

for class_id in CLASS_IDS:

    class_name = CLASS_NAMES[class_id]

    class_data = feature_df[
        feature_df["actual_class_id"] == class_id
    ]

    correct_data = class_data[
        class_data["correct"] == True
    ]

    incorrect_data = class_data[
        class_data["correct"] == False
    ]

    for feature in selected_features:

        correct_values = correct_data[
            feature
        ].to_numpy(dtype=np.float64)

        incorrect_values = incorrect_data[
            feature
        ].to_numpy(dtype=np.float64)

        correct_values = correct_values[
            np.isfinite(correct_values)
        ]

        incorrect_values = incorrect_values[
            np.isfinite(incorrect_values)
        ]

        if (
            len(correct_values) < 2
            or len(incorrect_values) < 2
        ):
            continue

        correct_mean = float(
            np.mean(correct_values)
        )

        incorrect_mean = float(
            np.mean(incorrect_values)
        )

        correct_std = float(
            np.std(correct_values, ddof=1)
        )

        incorrect_std = float(
            np.std(incorrect_values, ddof=1)
        )

        pooled_variance = (
            (
                (len(correct_values) - 1)
                * correct_std ** 2
            )
            +
            (
                (len(incorrect_values) - 1)
                * incorrect_std ** 2
            )
        ) / (
            len(correct_values)
            + len(incorrect_values)
            - 2
        )

        pooled_std = float(
            np.sqrt(max(pooled_variance, 0.0))
        )

        if pooled_std > 1e-12:
            smd = (
                incorrect_mean - correct_mean
            ) / pooled_std
        elif np.isclose(
            incorrect_mean,
            correct_mean,
        ):
            smd = 0.0
        else:
            smd = np.nan

        ks = ks_2samp(
            incorrect_values,
            correct_values,
        )

        analysis_records.append({
            "actual_class_id": class_id,
            "actual_class": class_name,
            "feature": feature,
            "correct_count": len(correct_values),
            "incorrect_count": len(incorrect_values),
            "correct_mean": correct_mean,
            "incorrect_mean": incorrect_mean,
            "correct_std": correct_std,
            "incorrect_std": incorrect_std,
            "mean_difference_incorrect_minus_correct": (
                incorrect_mean - correct_mean
            ),
            "standardized_mean_difference": float(smd),
            "absolute_smd": (
                abs(float(smd))
                if np.isfinite(smd)
                else np.nan
            ),
            "ks_statistic": float(ks.statistic),
            "ks_p_value": float(ks.pvalue),
        })

analysis_df = pd.DataFrame(analysis_records)

if analysis_df.empty:
    raise RuntimeError(
        "No valid correct-versus-incorrect comparisons."
    )

analysis_df = analysis_df.sort_values(
    ["actual_class_id", "absolute_smd"],
    ascending=[True, False],
)


# ============================================================
# CLASS SUMMARY
# ============================================================

summary_records = []

for class_id in CLASS_IDS:

    class_name = CLASS_NAMES[class_id]

    population = merged[
        merged["actual_class_id"] == class_id
    ]

    sampled = feature_df[
        feature_df["actual_class_id"] == class_id
    ]

    correct_population = int(
        population["correct"].sum()
    )

    incorrect_population = int(
        (~population["correct"]).sum()
    )

    sampled_correct = int(
        sampled["correct"].sum()
    )

    sampled_incorrect = int(
        (~sampled["correct"]).sum()
    )

    population_total = len(population)

    error_rate = (
        incorrect_population / population_total
        if population_total
        else np.nan
    )

    class_analysis = analysis_df[
        analysis_df["actual_class_id"] == class_id
    ]

    top_features = class_analysis.head(5)

    summary_records.append({
        "actual_class_id": class_id,
        "actual_class": class_name,
        "population_fields": population_total,
        "population_correct": correct_population,
        "population_incorrect": incorrect_population,
        "population_error_rate": error_rate,
        "sampled_correct": sampled_correct,
        "sampled_incorrect": sampled_incorrect,
        "features_analyzed": len(class_analysis),
        "mean_absolute_smd": (
            float(class_analysis["absolute_smd"].mean())
            if len(class_analysis)
            else np.nan
        ),
        "top_1_feature": (
            top_features.iloc[0]["feature"]
            if len(top_features) >= 1
            else None
        ),
        "top_1_absolute_smd": (
            float(top_features.iloc[0]["absolute_smd"])
            if len(top_features) >= 1
            else np.nan
        ),
        "top_2_feature": (
            top_features.iloc[1]["feature"]
            if len(top_features) >= 2
            else None
        ),
        "top_3_feature": (
            top_features.iloc[2]["feature"]
            if len(top_features) >= 3
            else None
        ),
    })

summary_df = pd.DataFrame(summary_records)


# ============================================================
# SAVE OUTPUTS
# ============================================================

print("\nSaving RF-13 outputs...")

# Recheck immediately before writing.
for output_path in OUTPUT_FILES:
    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {output_path}"
        )

feature_df.to_csv(
    OUTPUT_FEATURES,
    index=False,
)

analysis_df.to_csv(
    OUTPUT_ANALYSIS,
    index=False,
)

summary_df.to_csv(
    OUTPUT_SUMMARY,
    index=False,
)

metadata = {
    "experiment": "RF-13 Error-Conditioned Feature Analysis",
    "region": "FRH02",
    "year": 2017,
    "level": "L2A",
    "model_path": str(MODEL_PATH),
    "model_experiment": str(bundle["experiment"]),
    "predictions_path": str(PREDICTIONS_PATH),
    "selected_feature_count": len(selected_features),
    "selected_features": selected_features,
    "sample_limit_per_class_correctness_group": SAMPLE_PER_GROUP,
    "random_state": RANDOM_STATE,
    "requested_sample_count": len(sampled_fields),
    "successful_feature_extractions": successful,
    "failed_feature_extractions": failed,
    "saved_feature_records": len(feature_df),
    "analysis_rows": len(analysis_df),
    "class_ids": CLASS_IDS,
    "class_names": CLASS_NAMES,
    "comparison": (
        "Incorrect fields minus correct fields, "
        "within each actual class."
    ),
    "interpretation_note": (
        "SMD and KS describe sampled feature distribution "
        "differences. They do not establish causation."
    ),
    "outputs": [
        str(path)
        for path in OUTPUT_FILES
    ],
}

with open(
    OUTPUT_METADATA,
    "w",
    encoding="utf-8",
) as file:
    json.dump(
        metadata,
        file,
        indent=4,
    )


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("RF-13 COMPLETED")
print("=" * 70)

print("Successful extractions:", successful)
print("Failed extractions:", failed)
print("Saved feature records:", len(feature_df))
print("Selected features:", len(selected_features))
print("Analysis rows:", len(analysis_df))

print("\nCLASS SUMMARY")
print(
    summary_df[
        [
            "actual_class",
            "population_error_rate",
            "sampled_correct",
            "sampled_incorrect",
            "top_1_feature",
            "top_1_absolute_smd",
        ]
    ].to_string(index=False)
)

print("\nTOP 10 FEATURE DIFFERENCES BY CLASS")

for class_id in CLASS_IDS:

    class_name = CLASS_NAMES[class_id]

    print(f"\n{class_name.upper()}")

    display = analysis_df[
        analysis_df["actual_class_id"] == class_id
    ].head(10)

    print(
        display[
            [
                "feature",
                "standardized_mean_difference",
                "ks_statistic",
                "correct_mean",
                "incorrect_mean",
            ]
        ].to_string(index=False)
    )

print("\nMEADOW ERROR ANALYSIS")

for class_id in [7, 8]:

    class_name = CLASS_NAMES[class_id]

    print(f"\n{class_name.upper()}")

    display = analysis_df[
        analysis_df["actual_class_id"] == class_id
    ].head(15)

    print(
        display[
            [
                "feature",
                "standardized_mean_difference",
                "ks_statistic",
            ]
        ].to_string(index=False)
    )

print("\nOUTPUT DIRECTORY:")
print(REPORT_DIR)

for path in OUTPUT_FILES:
    print(path.name, "|", path.stat().st_size, "bytes")

print("\nRF-13 analysis finished successfully.")
