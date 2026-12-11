import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from .build_dataset import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_training_dataset,
)
from .predict import predict_next_window


PROJECT_ROOT = Path(__file__).resolve().parents[4]
MONTHLY_METRICS_PATH = PROJECT_ROOT / "reports" / "time_window_metrics.csv"
BASELINE_PATH = PROJECT_ROOT / "reports" / "baseline_metrics.json"
MODEL_PATH = PROJECT_ROOT / "models" / "degradation_prediction_model.joblib"
METRICS_PATH = PROJECT_ROOT / "reports" / "degradation_prediction_metrics.json"
PREDICTION_PATH = PROJECT_ROOT / "reports" / "degradation_prediction.json"

DEGRADATION_THRESHOLD = 0.05
MINIMUM_RECORDS = 100
RISK_THRESHOLD = 0.5


def create_model() -> Pipeline:
    """Create a small, interpretable classifier for historical windows."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=42),
            ),
        ]
    )


def main() -> None:
    if not MONTHLY_METRICS_PATH.exists():
        raise FileNotFoundError(
            f"Monthly metrics file not found: {MONTHLY_METRICS_PATH}"
        )
    if not BASELINE_PATH.exists():
        raise FileNotFoundError(
            f"Baseline metrics file not found: {BASELINE_PATH}"
        )

    monthly_metrics = pd.read_csv(MONTHLY_METRICS_PATH)
    with BASELINE_PATH.open("r", encoding="utf-8") as file:
        baseline_f1 = float(json.load(file)["f1_score"])

    training_data = build_training_dataset(
        monthly_metrics,
        baseline_f1=baseline_f1,
        threshold=DEGRADATION_THRESHOLD,
        minimum_records=MINIMUM_RECORDS,
    )
    features = training_data[FEATURE_COLUMNS]
    labels = training_data[TARGET_COLUMN]

    # Keep the latest windows separate for a chronological holdout evaluation.
    split_index = int(len(training_data) * 0.8)
    if split_index < 2 or split_index >= len(training_data):
        raise ValueError("Not enough windows for a chronological holdout.")

    train_features = features.iloc[:split_index]
    test_features = features.iloc[split_index:]
    train_labels = labels.iloc[:split_index]
    test_labels = labels.iloc[split_index:]
    if train_labels.nunique() < 2:
        raise ValueError(
            "The training period contains only one class; "
            "more historical windows are needed."
        )

    evaluation_model = create_model()
    evaluation_model.fit(train_features, train_labels)
    predictions = evaluation_model.predict(test_features)
    positive_class_index = list(
        evaluation_model.named_steps["classifier"].classes_
    ).index(1)
    probabilities = evaluation_model.predict_proba(test_features)[
        :, positive_class_index
    ]
    holdout_has_both_classes = test_labels.nunique() == 2

    holdout_metrics = {
        "accuracy": float(accuracy_score(test_labels, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(test_labels, predictions)
        ),
        "precision": float(
            precision_score(test_labels, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(test_labels, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(test_labels, predictions, zero_division=0)
        ),
        "roc_auc": (
            float(roc_auc_score(test_labels, probabilities))
            if holdout_has_both_classes
            else None
        ),
        "confusion_matrix": confusion_matrix(
            test_labels, predictions, labels=[0, 1]
        ).tolist(),
    }

    # Refit with all available windows before saving the model for forecasts.
    final_model = create_model()
    final_model.fit(features, labels)
    model_artifact = {
        "model": final_model,
        "feature_columns": FEATURE_COLUMNS,
        "baseline_f1": baseline_f1,
        "degradation_threshold": DEGRADATION_THRESHOLD,
        "minimum_records": MINIMUM_RECORDS,
        "risk_threshold": RISK_THRESHOLD,
        "training_windows": len(training_data),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_artifact, MODEL_PATH)

    holdout_rows = []
    for index, (_, row) in enumerate(
        training_data.iloc[split_index:].iterrows()
    ):
        holdout_rows.append(
            {
                "source_window": str(row["window"]),
                "target_window": str(row["next_window"]),
                "actual_degradation": int(test_labels.iloc[index]),
                "predicted_degradation": int(predictions[index]),
                "degradation_probability": float(probabilities[index]),
            }
        )

    metrics_report = {
        "model": "LogisticRegression",
        "evaluation": "Chronological 80/20 holdout",
        "target_definition": (
            "Whether the next eligible window's F1 score is at least "
            f"{DEGRADATION_THRESHOLD:.2f} below baseline F1."
        ),
        "baseline_f1": baseline_f1,
        "degradation_threshold": DEGRADATION_THRESHOLD,
        "minimum_records": MINIMUM_RECORDS,
        "feature_columns": FEATURE_COLUMNS,
        "training_windows": len(train_features),
        "holdout_windows": len(test_features),
        "training_class_counts": {
            str(label): int(count)
            for label, count in train_labels.value_counts().sort_index().items()
        },
        "holdout_class_counts": {
            str(label): int(count)
            for label, count in test_labels.value_counts().sort_index().items()
        },
        "holdout_metrics": holdout_metrics,
        "holdout_predictions": holdout_rows,
        "limitation": (
            f"The chronological holdout contains only {len(test_features)} "
            "windows. Treat this historical forecast model as exploratory, "
            "not as an autonomous production alert."
        ),
    }

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(metrics_report, file, indent=4)

    prediction = predict_next_window(monthly_metrics, model_artifact)
    with PREDICTION_PATH.open("w", encoding="utf-8") as file:
        json.dump(prediction, file, indent=4)

    print(f"Model saved to: {MODEL_PATH}")
    print(f"Evaluation metrics saved to: {METRICS_PATH}")
    print(f"Next-window forecast saved to: {PREDICTION_PATH}")
    print("Chronological holdout metrics:")
    for metric, value in holdout_metrics.items():
        print(f"  {metric}: {value}")


if __name__ == "__main__":
    main()