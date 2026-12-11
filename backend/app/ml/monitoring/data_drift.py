
import json
from pathlib import Path

import pandas as pd
from scipy.stats import ks_2samp


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DATA_PATH = Path("raw_data/hotel_bookings.csv")
OUTPUT_PATH = Path("reports/data_drift_report.json")

TARGET = "is_canceled"

DROP_COLUMNS = [
    "reservation_status",
    "reservation_status_date",
    "company"
]

P_VALUE_THRESHOLD = 0.05


# --------------------------------------------------
# 2. INPUT FEATURE DRIFT DETECTION
# --------------------------------------------------

def detect_data_drift(reference_data, current_data):

    results = []

    # Exclude target and non-input columns
    excluded_columns = DROP_COLUMNS + [
        TARGET,
        "arrival_month_num"
    ]

    numeric_columns = reference_data.select_dtypes(
        include="number"
    ).columns

    for feature in numeric_columns:

        if feature in excluded_columns:
            continue

        reference_values = (
            reference_data[feature].dropna()
        )

        current_values = (
            current_data[feature].dropna()
        )

        if len(reference_values) < 2 or len(current_values) < 2:
            continue

        if (
            reference_values.nunique() <= 1
            and current_values.nunique() <= 1
        ):
            continue

        ks_statistic, p_value = ks_2samp(
            reference_values,
            current_values
        )

        results.append({
            "feature": feature,
            "reference_records": int(len(reference_values)),
            "current_records": int(len(current_values)),
            "ks_statistic": float(ks_statistic),
            "p_value": float(p_value),
            "drift_detected": bool(
                p_value < P_VALUE_THRESHOLD
            )
        })

    results.sort(
        key=lambda item: item["p_value"]
    )

    return results


# --------------------------------------------------
# 3. TARGET DISTRIBUTION MONITORING
# --------------------------------------------------

def detect_target_drift(reference_data, current_data):

    reference_distribution = (
        reference_data[TARGET]
        .value_counts(normalize=True)
        .sort_index()
        .to_dict()
    )

    current_distribution = (
        current_data[TARGET]
        .value_counts(normalize=True)
        .sort_index()
        .to_dict()
    )

    all_classes = set(reference_distribution) | set(
        current_distribution
    )

    proportion_changes = {}

    for class_value in all_classes:

        reference_value = reference_distribution.get(
            class_value, 0.0
        )

        current_value = current_distribution.get(
            class_value, 0.0
        )

        proportion_changes[str(class_value)] = float(
            current_value - reference_value
        )

    return {
        "available": True,
        "reference_distribution": {
            str(k): float(v)
            for k, v in reference_distribution.items()
        },
        "current_distribution": {
            str(k): float(v)
            for k, v in current_distribution.items()
        },
        "proportion_changes": proportion_changes,
        "interpretation": (
            "Descriptive comparison of target proportions. "
            "Review large changes; this is not a significance test."
        )
    }


# --------------------------------------------------
# 4. MAIN FUNCTION
# --------------------------------------------------

def main():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH.resolve()}"
        )

    print("Loading hotel booking dataset...")

    df = pd.read_csv(DATA_PATH)

    if TARGET not in df.columns:
        raise ValueError(
            f"Required target column '{TARGET}' was not found."
        )

    if len(df) < 10:
        raise ValueError(
            "Not enough records for drift detection."
        )

    # Remove columns that should not be model inputs.
    # Keep target for separate monitoring.
    df = df.drop(
        columns=DROP_COLUMNS,
        errors="ignore"
    )

    # Remove constant columns, except target.
    constant_columns = [
        column
        for column in df.columns
        if column != TARGET
        and df[column].nunique(dropna=True) <= 1
    ]

    df = df.drop(columns=constant_columns)

    # --------------------------------------------------
    # 5. CONVERT MONTH AND SORT CHRONOLOGICALLY
    # --------------------------------------------------

    months = {
        "January": 1,
        "February": 2,
        "March": 3,
        "April": 4,
        "May": 5,
        "June": 6,
        "July": 7,
        "August": 8,
        "September": 9,
        "October": 10,
        "November": 11,
        "December": 12
    }

    required_date_columns = [
        "arrival_date_year",
        "arrival_date_month",
        "arrival_date_day_of_month"
    ]

    missing_columns = [
        column
        for column in required_date_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing date columns: {missing_columns}"
        )

    df["arrival_month_num"] = (
        df["arrival_date_month"].map(months)
    )

    if df["arrival_month_num"].isna().any():
        raise ValueError("Some arrival months could not be converted.")

    df = df.sort_values(
        by=[
            "arrival_date_year",
            "arrival_month_num",
            "arrival_date_day_of_month"
        ]
    ).reset_index(drop=True)

    # --------------------------------------------------
    # 6. CHRONOLOGICAL 80/20 SPLIT
    # --------------------------------------------------

    split_index = int(len(df) * 0.80)

    reference_data = df.iloc[:split_index].copy()
    current_data = df.iloc[split_index:].copy()

    print("\nChronological data split")
    print("------------------------")

    print("Reference records:", len(reference_data))
    print("Current records:", len(current_data))

    print(
        "Reference cancellation rate:",
        round(float(reference_data[TARGET].mean()), 4)
    )

    print(
        "Current cancellation rate:",
        round(float(current_data[TARGET].mean()), 4)
    )

    print(
        "Reference date range:",
        reference_data["arrival_date_year"].min(),
        "to",
        reference_data["arrival_date_year"].max()
    )

    print(
        "Current date range:",
        current_data["arrival_date_year"].min(),
        "to",
        current_data["arrival_date_year"].max()
    )

    # --------------------------------------------------
    # 7. RUN INPUT FEATURE DRIFT DETECTION
    # --------------------------------------------------

    feature_results = detect_data_drift(
        reference_data,
        current_data
    )

    drifted_features = [
        result
        for result in feature_results
        if result["drift_detected"]
    ]

    # --------------------------------------------------
    # 8. RUN TARGET DISTRIBUTION MONITORING
    # --------------------------------------------------

    target_results = detect_target_drift(
        reference_data,
        current_data
    )

    # --------------------------------------------------
    # 9. CREATE FINAL REPORT
    # --------------------------------------------------

    report = {
        "comparison_type": "offline_historical",
        "total_records": int(len(df)),
        "reference_records": int(len(reference_data)),
        "current_records": int(len(current_data)),
        "features_checked": int(len(feature_results)),
        "drifted_features": int(len(drifted_features)),
        "p_value_threshold": P_VALUE_THRESHOLD,
        "features": feature_results,
        "target_drift": target_results,
        "notes": [
            "Historical offline drift analysis.",
            "Arrival dates are not actual booking creation dates.",
            "Target distribution is monitored separately.",
            "Statistical significance does not always mean practical importance.",
            "Multiple testing correction is not applied."
        ]
    }

    # --------------------------------------------------
    # 10. SAVE REPORT
    # --------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4
        )

    # --------------------------------------------------
    # 11. DISPLAY RESULTS
    # --------------------------------------------------

    print("\nData Drift Detection")
    print("--------------------")

    print("Reference records:", len(reference_data))
    print("Current records:", len(current_data))

    print("Input features checked:", len(feature_results))
    print("Input features drifted:", len(drifted_features))

    print("\nTop drifted input features:")

    for result in drifted_features[:10]:

        print(
            result["feature"],
            "| KS =", round(result["ks_statistic"], 4),
            "| p-value =", result["p_value"]
        )

    print("\nTarget distribution comparison:")

    print(
        json.dumps(
            target_results,
            indent=4
        )
    )

    print("\nReport saved to:", OUTPUT_PATH.resolve())


# --------------------------------------------------
# 12. EXECUTION
# --------------------------------------------------

if __name__ == "__main__":
    main()
