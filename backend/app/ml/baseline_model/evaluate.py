
import json
from pathlib import Path

import pandas as pd
import joblib
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[4]

# File paths
DATA_PATH = PROJECT_ROOT / "raw_data" / "hotel_bookings.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "hotel_cancellation_model.joblib"
BASELINE_PATH = PROJECT_ROOT / "reports" / "baseline_metrics.json"


def evaluate_model():
    print("Loading dataset...")

    df = pd.read_csv(DATA_PATH)

    # Create an approximate chronological date using arrival details
    month_order = {
        "January": 1, "February": 2, "March": 3,
        "April": 4, "May": 5, "June": 6,
        "July": 7, "August": 8, "September": 9,
        "October": 10, "November": 11, "December": 12,
    }

    df["arrival_date"] = pd.to_datetime(
        {
            "year": df["arrival_date_year"],
            "month": df["arrival_date_month"].map(month_order),
            "day": df["arrival_date_day_of_month"],
        },
        errors="coerce",
    )

    # Create the feature expected by the saved model
    df["arrival_month_num"] = df["arrival_date_month"].map(month_order)
    df = df.dropna(subset=["arrival_date", "is_canceled"])
    df = df.sort_values("arrival_date").reset_index(drop=True)

    # Use the latest 20% as held-out test data
    split_index = int(len(df) * 0.80)
    test_df = df.iloc[split_index:].copy()

    # Match the feature exclusions used during training
    excluded_columns = [
        "is_canceled",
        "reservation_status",
        "reservation_status_date",
        "company",
        "arrival_date",
        "arrival_date_month",
    ]

    X_test = test_df.drop(
        columns=excluded_columns,
        errors="ignore",
    )
    y_test = test_df["is_canceled"].astype(int)

    print("Loading saved model...")
    model = joblib.load(MODEL_PATH)

    print("Generating predictions...")
    y_pred = model.predict(X_test)

    current_metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_test, y_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, y_pred, zero_division=0
        ),
    }

    print("\nCurrent Evaluation Metrics")
    print("--------------------------")
    for name, value in current_metrics.items():
        print(f"{name}: {value:.4f}")

    # Load baseline and check for degradation
    with BASELINE_PATH.open("r", encoding="utf-8") as file:
        baseline_metrics = json.load(file)

    baseline_f1 = baseline_metrics["f1_score"]
    current_f1 = current_metrics["f1_score"]
    threshold = 0.05
    f1_drop = baseline_f1 - current_f1

    print("\nPerformance Monitoring")
    print("----------------------")
    print(f"Baseline F1-score: {baseline_f1:.4f}")
    print(f"Current F1-score:  {current_f1:.4f}")
    print(f"F1-score drop:     {f1_drop:.4f}")

    if f1_drop >= threshold:
        print("ALERT: Performance degradation detected!")
    else:
        print("OK: No degradation alert triggered.")

    # Save the evaluation results
    report_path = PROJECT_ROOT / "reports" / "current_evaluation.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "test_records": len(test_df),
                "metrics": current_metrics,
                "baseline_f1": baseline_f1,
                "f1_drop": f1_drop,
                "threshold": threshold,
                "degradation_detected": f1_drop >= threshold,
            },
            file,
            indent=4,
        )

    print(f"\nEvaluation report saved to: {report_path}")


if __name__ == "__main__":
    evaluate_model()
