import pandas as pd


REQUIRED_COLUMNS = {"window", "records", "f1_score"}


def generate_degradation_labels(
    monthly_metrics: pd.DataFrame,
    baseline_f1: float,
    threshold: float = 0.05,
    minimum_records: int = 100,
) -> pd.DataFrame:
    """Label each window using degradation observed in the next window."""
    missing_columns = REQUIRED_COLUMNS - set(monthly_metrics.columns)
    if missing_columns:
        raise ValueError(
            "Monthly metrics are missing required columns: "
            f"{sorted(missing_columns)}"
        )

    baseline_f1 = float(baseline_f1)
    threshold = float(threshold)
    if not 0 <= baseline_f1 <= 1:
        raise ValueError("baseline_f1 must be between 0 and 1.")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")
    if minimum_records < 1:
        raise ValueError("minimum_records must be at least 1.")

    data = monthly_metrics.copy()
    data["_window_date"] = pd.to_datetime(data["window"], errors="coerce")
    data["records"] = pd.to_numeric(data["records"], errors="coerce")
    data["f1_score"] = pd.to_numeric(data["f1_score"], errors="coerce")

    if data["_window_date"].isna().any():
        raise ValueError("Monthly window values must be valid dates.")
    if data[["records", "f1_score"]].isna().any().any():
        raise ValueError("Records and F1 values must be numeric.")
    if (data["records"] < 0).any():
        raise ValueError("Monthly record counts cannot be negative.")
    if not data["f1_score"].between(0, 1).all():
        raise ValueError("Monthly F1 scores must be between 0 and 1.")

    data = data.sort_values("_window_date").reset_index(drop=True)
    if data["_window_date"].duplicated().any():
        raise ValueError("Monthly metrics must contain unique windows.")

    data["next_window"] = data["window"].astype(str).shift(-1)
    next_records = data["records"].shift(-1)
    next_f1 = data["f1_score"].shift(-1)
    valid_next_window = next_records >= minimum_records

    labels = pd.Series(pd.NA, index=data.index, dtype="Int64")
    labels.loc[valid_next_window] = (
        (baseline_f1 - next_f1.loc[valid_next_window]) >= threshold
    ).astype(int)
    data["degradation_label"] = labels

    return data.drop(columns="_window_date")