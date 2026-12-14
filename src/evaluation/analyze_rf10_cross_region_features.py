
from pathlib import Path
import gc
import json
import time

import h5py
import numpy as np
import pandas as pd

from scipy.stats import ks_2samp


# ============================================================
# RF-10: CROSS-REGION FEATURE DISTRIBUTION ANALYSIS
#
# FRH01 vs FRH02
# Uses exact RF06 feature extraction: 114 features.
# No training. No model modification.
# No existing report or model is overwritten.
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "breizhcrops_official"
    / "2017"
    / "L2A"
)

REPORT_DIR = PROJECT_DIR / "reports" / "rf10"

REGIONS = ["frh01", "frh02"]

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

SAMPLE_PER_CLASS = 1000
RANDOM_STATE = 42
BATCH_SIZE = 250

OUTPUT_FEATURES = REPORT_DIR / "rf10_feature_distributions.csv"
OUTPUT_SUMMARY = REPORT_DIR / "rf10_distribution_shift_summary.csv"
OUTPUT_CLASS = REPORT_DIR / "rf10_classwise_distribution_shift.csv"
OUTPUT_METADATA = REPORT_DIR / "rf10_metadata.json"


# ============================================================
# SAFETY CHECKS
# ============================================================

REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUTS = [
    OUTPUT_FEATURES,
    OUTPUT_SUMMARY,
    OUTPUT_CLASS,
    OUTPUT_METADATA,
]

for path in OUTPUTS:
    if path.exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite: {path}"
        )

for region in REGIONS:
    for suffix in [".h5", ".csv"]:
        path = DATA_DIR / f"{region}{suffix}"

        if not path.exists():
            raise FileNotFoundError(path)


# ============================================================
# EXACT RF06 FEATURE EXTRACTION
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
        raise ValueError(
            f"Unexpected field shape: {raw.shape}"
        )

    raw = raw[np.isfinite(raw).all(axis=1)]

    if len(raw) < 2:
        raise ValueError("Fewer than two valid observations.")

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

        names.extend([value_name, timing_name])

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

        names.extend([range_name, change_name])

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
# SELECT STRATIFIED FIELD SAMPLES
# ============================================================

def select_sample(index, region):

    samples = []

    for class_id in CLASS_IDS:

        class_rows = index[
            index["classid"] == class_id
        ]

        if class_rows.empty:
            print(
                f"WARNING: {region} has no "
                f"{CLASS_NAMES[class_id]} fields."
            )
            continue

        n = min(
            SAMPLE_PER_CLASS,
            len(class_rows),
        )

        sampled = class_rows.sample(
            n=n,
            random_state=RANDOM_STATE,
        ).copy()

        samples.append(sampled)

        print(
            f"{region} | {CLASS_NAMES[class_id]}: "
            f"{n:,} sampled from {len(class_rows):,}"
        )

    if not samples:
        raise ValueError(
            f"No valid class samples for {region}."
        )

    result = pd.concat(
        samples,
        ignore_index=True,
    )

    result["region"] = region

    return result


# ============================================================
# EXTRACT FEATURES FROM HDF5
# ============================================================

def extract_region_features(region):

    print("\n" + "=" * 65)
    print(f"PROCESSING {region.upper()}")
    print("=" * 65)

    index_path = DATA_DIR / f"{region}.csv"
    h5_path = DATA_DIR / f"{region}.h5"

    index = pd.read_csv(index_path)

    required_columns = [
        "id",
        "classid",
        "classname",
        "path",
    ]

    for column in required_columns:

        if column not in index.columns:
            raise ValueError(
                f"{region} CSV missing column: {column}"
            )

    index["classid"] = pd.to_numeric(
        index["classid"],
        errors="coerce",
    )

    index = index[
        index["classid"].isin(CLASS_IDS)
    ].copy()

    index["classid"] = index["classid"].astype(int)

    sampled = select_sample(index, region)

    records = []

    successful = 0
    failed = 0

    started = time.time()

    with h5py.File(h5_path, "r") as h5:

        for start in range(
            0,
            len(sampled),
            BATCH_SIZE,
        ):

            batch = sampled.iloc[
                start:start + BATCH_SIZE
            ]

            for row in batch.itertuples(
                index=False
            ):

                try:

                    h5_path_field = str(row.path)

                    raw = h5[
                        h5_path_field
                    ][()]

                    vector, names = extract_features_rf06(
                        raw
                    )

                    record = {
                        "region": region,
                        "field_id": str(row.id),
                        "class_id": int(row.classid),
                        "class_name": str(row.classname),
                    }

                    record.update(
                        dict(zip(names, vector.tolist()))
                    )

                    records.append(record)

                    successful += 1

                except Exception as exc:

                    failed += 1

                    if failed <= 10:

                        print(
                            "FAILED:",
                            row.id,
                            str(exc)[:200],
                        )

            processed = min(
                start + BATCH_SIZE,
                len(sampled),
            )

            elapsed = (
                time.time() - started
            ) / 60.0

            print(
                f"{region}: "
                f"{processed:,}/{len(sampled):,} | "
                f"Success: {successful:,} | "
                f"Failed: {failed:,} | "
                f"Elapsed: {elapsed:.1f} min"
            )

            gc.collect()

    if not records:
        raise RuntimeError(
            f"No features extracted for {region}."
        )

    result = pd.DataFrame(records)

    print(
        f"\n{region.upper()} COMPLETED: "
        f"{successful:,} successful, "
        f"{failed:,} failed."
    )

    return result, successful, failed


# ============================================================
# FEATURE DISTRIBUTION COMPARISON
# ============================================================

def calculate_shift(group_a, group_b):

    a = np.asarray(
        group_a,
        dtype=np.float64,
    )

    b = np.asarray(
        group_b,
        dtype=np.float64,
    )

    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]

    if len(a) < 2 or len(b) < 2:

        return {
            "frh01_mean": np.nan,
            "frh02_mean": np.nan,
            "standardized_mean_difference": np.nan,
            "ks_statistic": np.nan,
            "ks_p_value": np.nan,
            "frh01_count": len(a),
            "frh02_count": len(b),
        }

    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))

    std_a = float(np.std(a, ddof=1))
    std_b = float(np.std(b, ddof=1))

    pooled_std = np.sqrt(
        (std_a ** 2 + std_b ** 2) / 2.0
    )

    if pooled_std > 1e-12:

        smd = (
            mean_b - mean_a
        ) / pooled_std

    else:
        smd = 0.0

    ks = ks_2samp(
        a,
        b,
        alternative="two-sided",
        method="auto",
    )

    return {
        "frh01_mean": mean_a,
        "frh02_mean": mean_b,
        "standardized_mean_difference": float(smd),
        "ks_statistic": float(ks.statistic),
        "ks_p_value": float(ks.pvalue),
        "frh01_count": len(a),
        "frh02_count": len(b),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    started = time.time()

    all_regions = []

    extraction_metadata = {}

    for region in REGIONS:

        result, successful, failed = (
            extract_region_features(region)
        )

        all_regions.append(result)

        extraction_metadata[region] = {
            "successful": successful,
            "failed": failed,
        }

        del result

        gc.collect()

    print("\nCombining extracted feature data...")

    combined = pd.concat(
        all_regions,
        ignore_index=True,
    )

    feature_names = [
        column
        for column in combined.columns
        if column not in [
            "region",
            "field_id",
            "class_id",
            "class_name",
        ]
    ]

    if len(feature_names) != 114:

        raise ValueError(
            f"Expected 114 features, got "
            f"{len(feature_names)}."
        )

    print("Feature count:", len(feature_names))
    print("Total sampled fields:", len(combined))

    # Save feature-level dataset.

    combined.to_csv(
        OUTPUT_FEATURES,
        index=False,
    )

    print(
        "Saved:",
        OUTPUT_FEATURES,
    )

    # Overall comparison, balanced by sampled classes.

    overall_rows = []

    frh01 = combined[
        combined["region"] == "frh01"
    ]

    frh02 = combined[
        combined["region"] == "frh02"
    ]

    for feature in feature_names:

        result = calculate_shift(
            frh01[feature],
            frh02[feature],
        )

        result["feature"] = feature

        overall_rows.append(result)

    overall = pd.DataFrame(overall_rows)

    overall["absolute_smd"] = (
        overall["standardized_mean_difference"]
        .abs()
    )

    overall["shift_category"] = pd.cut(
        overall["absolute_smd"],
        bins=[-np.inf, 0.1, 0.2, 0.5, 0.8, np.inf],
        labels=[
            "negligible",
            "small",
            "moderate",
            "large",
            "very large",
        ],
    )

    overall = overall.sort_values(
        "absolute_smd",
        ascending=False,
    )

    overall.to_csv(
        OUTPUT_SUMMARY,
        index=False,
    )

    # Class-wise comparison.

    class_rows = []

    for class_id in CLASS_IDS:

        class_name = CLASS_NAMES[class_id]

        a = frh01[
            frh01["class_id"] == class_id
        ]

        b = frh02[
            frh02["class_id"] == class_id
        ]

        if a.empty or b.empty:
            continue

        for feature in feature_names:

            result = calculate_shift(
                a[feature],
                b[feature],
            )

            result["class_id"] = class_id
            result["class_name"] = class_name
            result["feature"] = feature

            class_rows.append(result)

    class_report = pd.DataFrame(class_rows)

    class_report["absolute_smd"] = (
        class_report[
            "standardized_mean_difference"
        ].abs()
    )

    class_report.to_csv(
        OUTPUT_CLASS,
        index=False,
    )

    # Metadata.

    elapsed = (
        time.time() - started
    ) / 60.0

    metadata = {
        "experiment": "RF-10",
        "title": "Cross-Region Feature Distribution Analysis",
        "regions": REGIONS,
        "year": 2017,
        "level": "L2A",
        "feature_count": len(feature_names),
        "sample_per_class_per_region": SAMPLE_PER_CLASS,
        "random_state": RANDOM_STATE,
        "batch_size": BATCH_SIZE,
        "class_ids": CLASS_IDS,
        "class_names": CLASS_NAMES,
        "extraction": extraction_metadata,
        "total_sampled_fields": int(len(combined)),
        "elapsed_minutes": round(elapsed, 3),
        "feature_extraction": (
            "Exact RF06 114-feature implementation"
        ),
        "comparison_methods": [
            "Standardized mean difference",
            "Kolmogorov-Smirnov statistic",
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

    print("\n" + "=" * 65)
    print("RF-10 COMPLETED")
    print("=" * 65)

    print("Features:", len(feature_names))
    print("Sampled fields:", len(combined))
    print("Elapsed minutes:", round(elapsed, 2))

    print("\nTOP 15 FEATURES BY DISTRIBUTION SHIFT")

    print(
        overall[
            [
                "feature",
                "standardized_mean_difference",
                "ks_statistic",
                "shift_category",
            ]
        ].head(15).to_string(index=False)
    )

    print("\nOUTPUT FILES")

    for path in OUTPUTS:
        print(path)

    print("\nAdditional feature data:")
    print(OUTPUT_FEATURES)

    print("\nClass-wise report:")
    print(OUTPUT_CLASS)


if __name__ == "__main__":
    main()
