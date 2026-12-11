import pandas as pd

from .generate_labels import generate_degradation_labels


FEATURE_COLUMNS = [
    "records",
    "actual_cancellation_rate",
    "predicted_cancellation_rate",
    "f1_score",
    "recall",
    "month_number",
]
TARGET_COLUMN = "degradation_label"


def build_training_dataset(
    monthly_metrics: pd.DataFrame,
    baseline_f1: float,
    threshold: float = 0.05,
    minimum_records: int = 100,
) -> pd.DataFrame:
    """Build features from one window to predict the next window's label."""
    required_columns = {
        "window",
        "actual_cancellation_rate",
        "predicted_cancellation_rate",
        "recall",
    }
    missing_columns = required_columns - set(monthly_metrics.columns)
    if missing_columns:
        raise ValueError(
            "Monthly metrics are missing required columns: "
            f"{sorted(missing_columns)}"
        )

    data = generate_degradation_labels(
        monthly_metrics,
        baseline_f1=baseline_f1,
        threshold=threshold,
        minimum_records=minimum_records,
    )
    window_dates = pd.to_datetime(data["window"], errors="coerce")
    data["month_number"] = window_dates.dt.month

    for column in FEATURE_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.loc[
        (data["records"] >= minimum_records)
        & data[TARGET_COLUMN].notna()
    ].dropna(subset=FEATURE_COLUMNS)
    data[TARGET_COLUMN] = data[TARGET_COLUMN].astype(int)
    data = data.reset_index(drop=True)

    if len(data) < 10:
        raise ValueError(
            "At least 10 eligible consecutive windows are required "
            "to train the degradation predictor."
        )
    if data[TARGET_COLUMN].nunique() < 2:
        raise ValueError(
            "The historical windows contain only one degradation class. "
            "More examples are needed to train a classifier."
        )

    return data[
        ["window", "next_window", *FEATURE_COLUMNS, TARGET_COLUMN]
    ]