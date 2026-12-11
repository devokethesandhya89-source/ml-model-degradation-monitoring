
import json
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


def calculate_performance(y_true, y_pred):
    """Calculate classification performance metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
    }


def load_baseline_metrics(
    path="reports/baseline_metrics.json",
):
    """Load baseline metrics from a JSON file."""
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Baseline metrics file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def detect_performance_degradation(
    current_metrics,
    baseline_metrics,
    threshold=0.05,
):
    """
    Detect degradation when F1 drops by at least the threshold.

    Example:
    Baseline F1 = 0.80
    Current F1  = 0.72
    Drop        = 0.08
    Threshold   = 0.05
    Result      = degradation detected
    """
    baseline_f1 = float(baseline_metrics["f1_score"])
    current_f1 = float(current_metrics["f1_score"])
    drop = baseline_f1 - current_f1

    return {
        "baseline_f1": baseline_f1,
        "current_f1": current_f1,
        "f1_drop": round(drop, 4),
        "threshold": threshold,
        "degradation_detected": drop >= threshold,
    }


def monitor_monthly_performance(
    metrics_path="reports/time_window_metrics.csv",
    baseline_path="reports/baseline_metrics.json",
    output_path="reports/degradation_alerts.json",
    threshold=0.05,
    minimum_records=100,
):
    """Check monthly F1-scores and save degradation alerts."""
    import pandas as pd

    metrics_path = Path(metrics_path)
    output_path = Path(output_path)

    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Monthly metrics file not found: {metrics_path}"
        )

    monthly_metrics = pd.read_csv(metrics_path)
    baseline = load_baseline_metrics(baseline_path)

    required_columns = {"window", "records", "f1_score"}
    missing = required_columns - set(monthly_metrics.columns)

    if missing:
        raise ValueError(
            f"Monthly metrics file is missing columns: {sorted(missing)}"
        )

    baseline_f1 = float(baseline["f1_score"])
    alerts = []
    skipped_months = []

    for _, row in monthly_metrics.iterrows():
        month = str(row["window"])
        records = int(row["records"])
        current_f1 = float(row["f1_score"])

        # Skip small windows because their metrics may be unstable.
        if records < minimum_records:
            skipped_months.append({
                "month": month,
                "records": records,
                "reason": "Below minimum record count",
            })
            continue

        result = detect_performance_degradation(
            current_metrics={"f1_score": current_f1},
            baseline_metrics={"f1_score": baseline_f1},
            threshold=threshold,
        )

        if result["degradation_detected"]:
            alerts.append({
                "month": month,
                "records": records,
                **result,
                "severity": (
                    "HIGH"
                    if result["f1_drop"] >= 0.15
                    else "WARNING"
                ),
            })

    report = {
        "baseline_f1": baseline_f1,
        "threshold": threshold,
        "minimum_records": minimum_records,
        "months_evaluated": len(monthly_metrics),
        "alerts_count": len(alerts),
        "alerts": alerts,
        "skipped_months": skipped_months,
        "note": (
            "Exploratory offline evaluation. Arrival dates are "
            "approximations, not actual booking creation dates."
        ),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nMonthly Performance Monitoring")
    print("------------------------------")
    print(f"Baseline F1-score: {baseline_f1:.4f}")
    print(f"Allowed F1 drop:   {threshold:.4f}")
    print(f"Months evaluated: {len(monthly_metrics)}")
    print(f"Alerts generated: {len(alerts)}")

    if alerts:
        print("\nDEGRADATION ALERTS")

       
        for alert in alerts:
            print(
                f"{alert['month']} | "
                f"F1: {alert['current_f1']:.4f} | "
                f"Drop: {alert['f1_drop']:.4f} | "
                f"Severity: {alert['severity']}"
            )
    else:
        print("\nNo degradation alerts triggered.")

    print(f"\nAlert report saved to: {output_path}")

    return report


if __name__ == "__main__":
    monitor_monthly_performance()
