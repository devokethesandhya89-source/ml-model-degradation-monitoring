
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# File paths (run this script from your project root)
DATA_PATH = Path("raw_data/hotel_bookings.csv")
MODEL_PATH = Path("models/hotel_cancellation_model.joblib")
OUTPUT_PATH = Path("reports/time_window_metrics.csv")

TARGET = "is_canceled"

# Convert month names into numeric values
month_map = {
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
    "December": 12,
}

# These columns were excluded during baseline model training
DROP_COLUMNS = [
    TARGET,
    "reservation_status",
    "reservation_status_date",
    "company",
    "arrival_date",
    "arrival_date_month",
]


def main():
    # 1. Check whether the required files exist
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    # 2. Load the dataset
    df = pd.read_csv(DATA_PATH)

    # 3. Check required columns
    required_columns = [
        TARGET,
        "arrival_date_year",
        "arrival_date_month",
        "arrival_date_day_of_month",
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # 4. Create the numeric month feature
    df["arrival_month_num"] = (
        df["arrival_date_month"].map(month_map)
    )

    # 5. Create an approximate arrival date for ordering
    df["arrival_date"] = pd.to_datetime(
        {
            "year": df["arrival_date_year"],
            "month": df["arrival_month_num"],
            "day": df["arrival_date_day_of_month"],
        },
        errors="coerce",
    )

    # 6. Clean and sort the data chronologically
    df = df.dropna(
        subset=["arrival_date", TARGET]
    ).copy()

    df[TARGET] = df[TARGET].astype(int)

    df = (
        df.sort_values("arrival_date")
        .reset_index(drop=True)
    )

    if len(df) < 2:
        raise ValueError(
            "Not enough valid records to evaluate the model."
        )

    # 7. Use the latest 20% as the test period.
    # This matches the chronological split used in training.
    split_position = int(len(df) * 0.8)
    test_df = df.iloc[split_position:].copy()

    if test_df.empty:
        raise ValueError("The test dataset is empty.")

    # 8. Load the trained preprocessing + model pipeline
    model = joblib.load(MODEL_PATH)

    # 9. Evaluate each month in the held-out test period
    test_df["_window"] = (
        test_df["arrival_date"].dt.to_period("M")
    )

    results = []

    for window, window_df in test_df.groupby(
        "_window", sort=True
    ):
        # Keep exactly the features used during training
        X_window = window_df.drop(
            columns=DROP_COLUMNS,
            errors="ignore",
        )

        y_window = window_df[TARGET]

        # Generate predictions
        predictions = model.predict(X_window)

        # Calculate performance metrics
        results.append(
            {
                "window": str(window),
                "records": len(y_window),
                "actual_cancellations": int(
                    y_window.sum()
                ),
                "predicted_cancellations": int(
                    predictions.sum()
                ),
                "actual_cancellation_rate": float(
                    y_window.mean()
                ),
                "predicted_cancellation_rate": float(
                    predictions.mean()
                ),
                "accuracy": accuracy_score(
                    y_window, predictions
                ),
                "precision": precision_score(
                    y_window,
                    predictions,
                    zero_division=0,
                ),
                "recall": recall_score(
                    y_window,
                    predictions,
                    zero_division=0,
                ),
                "f1_score": f1_score(
                    y_window,
                    predictions,
                    zero_division=0,
                ),
            }
        )

    # 10. Create a DataFrame from the monthly results
    metrics = pd.DataFrame(results)

    if metrics.empty:
        raise ValueError(
            "No valid monthly evaluation windows were produced."
        )

    # 11. Save results to CSV
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics.to_csv(OUTPUT_PATH, index=False)

    # 12. Display results
    print("\nMonthly Model Evaluation — Test Period")
    print("---------------------------------------")
    print(metrics.round(4).to_string(index=False))

    print(f"\nTest records: {len(test_df)}")
    print(
        f"Test period: {test_df['arrival_date'].min().date()} "
        f"to {test_df['arrival_date'].max().date()}"
    )
    print(f"Results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
