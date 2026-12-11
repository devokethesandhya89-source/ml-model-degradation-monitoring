
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import json
import joblib
from pathlib import Path

# Download the Hotel Booking Demand dataset separately.
DATA_PATH = Path("raw_data/hotel_bookings.csv")
MODEL_PATH = Path("models/hotel_cancellation_model.joblib")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        "Dataset not found. Place hotel_bookings.csv "
        "inside the project's data folder."
    )

df = pd.read_csv(DATA_PATH)

# Remove columns that could reveal the outcome or are identifiers.
df = df.drop(
    columns=["reservation_status", "reservation_status_date", "company"],
    errors="ignore",
)

target = "is_canceled"

if target not in df.columns:
    raise ValueError(f"Missing target column: {target}")

X = df.drop(columns=[target])
y = df[target].astype(int)

# Create an approximate arrival date
month_map = {
    "January": 1, "February": 2, "March": 3,
    "April": 4, "May": 5, "June": 6,
    "July": 7, "August": 8, "September": 9,
    "October": 10, "November": 11, "December": 12,
}

df["arrival_month_num"] = df["arrival_date_month"].map(month_map)

df["arrival_date"] = pd.to_datetime(
    {
        "year": df["arrival_date_year"],
        "month": df["arrival_month_num"],
        "day": df["arrival_date_day_of_month"],
    },
    errors="coerce",
)

df = df.dropna(subset=["arrival_date", target]).copy()
df[target] = df[target].astype(int)
df = df.sort_values("arrival_date").reset_index(drop=True)


# Split chronologically by row position
split_position = int(len(df) * 0.8)

train_df = df.iloc[:split_position].copy()
test_df = df.iloc[split_position:].copy()

split_date = test_df["arrival_date"].min()

drop_columns = [
    target,
    "reservation_status",
    "reservation_status_date",
    "company",
    "arrival_date",
    "arrival_date_month",
]

X_train = train_df.drop(columns=drop_columns, errors="ignore")
y_train = train_df[target]

X_test = test_df.drop(columns=drop_columns, errors="ignore")
y_test = test_df[target]

numeric_cols = X_train.select_dtypes(include="number").columns.tolist()
categorical_cols = X_train.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_cols),
    ("categorical", categorical_pipeline, categorical_cols),
])

model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000)),
])

model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("\nChronological Model Evaluation")
print("------------------------------")
print("Training records:", len(train_df))
print("Testing records:", len(test_df))
print("Split arrival date:", split_date.date())
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
print("Precision:", round(precision_score(
    y_test, predictions, zero_division=0
), 4))
print("Recall:", round(recall_score(
    y_test, predictions, zero_division=0
), 4))
print("F1-score:", round(f1_score(
    y_test, predictions, zero_division=0
), 4))

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))
Path("models").mkdir(exist_ok=True)

import joblib
joblib.dump(model, "models/hotel_cancellation_model.joblib")

import json
joblib.dump(model, MODEL_PATH)

# Save baseline metrics for the degradation monitor
baseline_metrics = {
    "accuracy": accuracy_score(y_test, predictions),
    "precision": precision_score(
        y_test, predictions, zero_division=0
    ),
    "recall": recall_score(
        y_test, predictions, zero_division=0
    ),
    "f1_score": f1_score(
        y_test, predictions, zero_division=0
    ),
}

metrics_path = Path("reports/baseline_metrics.json")
metrics_path.parent.mkdir(parents=True, exist_ok=True)

with open(metrics_path, "w", encoding="utf-8") as file:
    json.dump(baseline_metrics, file, indent=4)

print(f"Baseline metrics saved to: {metrics_path}")


print("Model saved to models/hotel_cancellation_model.joblib")
