import json
from pathlib import Path

import joblib
import pandas as pd

from .build_dataset import FEATURE_COLUMNS


PROJECT_ROOT = Path(__file__).resolve().parents[4]
MONTHLY_METRICS_PATH = PROJECT_ROOT / "reports" / "time_window_metrics.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "degradation_prediction_model.joblib"
OUTPUT_PATH = PROJECT_ROOT / "reports" / "degradation_prediction.json"


def predict_next_window(
    monthly_metrics: pd.DataFrame,
    model_artifact: dict | None = None,
) -> dict:
    """Predict degradation risk for the month after the latest observed window."""
    required_columns = {
        "window",
        "records",
        "actual_cancellation_rate",
        "predicted_cancellation_rate",
        "f1_score",
        "recall",
    }
    missing_columns = required_columns - set(monthly_metrics.columns)
    if missing_columns:
        raise ValueError(
            "Monthly metrics are missing required columns: "
            f"{sorted(missing_columns)}"
        )

    if model_artifact is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Degradation prediction model not found: {MODEL_PATH}"
            )
        model_artifact = joblib.load(MODEL_PATH)

    data = monthly_metrics.copy()
    data["_window_date"] = pd.to_datetime(data["window"], errors="coerce")
    if data["_window_date"].isna().any():
        raise ValueError("Monthly window values must be valid dates.")
    data = data.sort_values("_window_date").reset_index(drop=True)

    latest = data.iloc[-1]
    minimum_records = int(model_artifact["minimum_records"])
    if int(latest["records"]) < minimum_records:
        raise ValueError(
            "The latest window does not contain enough records "
            "for a forecast."
        )

    latest_features = {
        column: latest[column] for column in FEATURE_COLUMNS
        if column != "month_number"
    }
    latest_features["month_number"] = latest["_window_date"].month
    feature_frame = pd.DataFrame(
        [[latest_features[column] for column in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS,
    )

    model = model_artifact["model"]
    probabilities = model.predict_proba(feature_frame)[0]
    classes = list(model.named_steps["classifier"].classes_)
    degradation_probability = float(probabilities[classes.index(1)])
    risk_threshold = float(model_artifact["risk_threshold"])
    predicted_degradation = degradation_probability >= risk_threshold
    forecast_month = latest["_window_date"].to_period("M") + 1

    if degradation_probability >= 0.75:
        risk_level = "High"
    elif predicted_degradation:
        risk_level = "Moderate"
    else:
        risk_level = "Low"

    return {
        "model": "LogisticRegression",
        "source_window": str(latest["window"]),
        "forecast_window": str(forecast_month),
        "source_records": int(latest["records"]),
        "degradation_probability": degradation_probability,
        "risk_threshold": risk_threshold,
        "predicted_degradation": bool(predicted_degradation),
        "risk_level": risk_level,
        "training_windows": int(model_artifact["training_windows"]),
        "interpretation": (
            "Exploratory forecast from historical monthly evaluation "
            "windows. This is not a real-time production prediction."
        ),
    }


def main() -> None:
    if not MONTHLY_METRICS_PATH.exists():
        raise FileNotFoundError(
            f"Monthly metrics file not found: {MONTHLY_METRICS_PATH}"
        )

    monthly_metrics = pd.read_csv(MONTHLY_METRICS_PATH)
    prediction = predict_next_window(monthly_metrics)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(prediction, file, indent=4)

    print(f"Forecast saved to: {OUTPUT_PATH}")
    print(
        f"Forecast window: {prediction['forecast_window']} | "
        f"risk: {prediction['risk_level']} "
        f"({prediction['degradation_probability']:.1%})"
    )


if __name__ == "__main__":
    main()