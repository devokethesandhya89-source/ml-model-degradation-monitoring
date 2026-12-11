# Historical ML Model Performance Monitoring and Degradation Detection

<p align="center">
  **An End-to-End Machine Learning Monitoring System**
  <br>
  Detecting Model Performance Degradation and Data Drift Using Python, FastAPI and Streamlit
</p>

---

## Project Overview

This project is an end-to-end machine learning monitoring prototype designed to evaluate model performance over historical time windows and identify potential model degradation and data drift.

The system uses the Hotel Booking Demand dataset to predict hotel booking cancellations. It establishes baseline model performance, evaluates performance across historical periods, detects changes in feature distributions, and generates degradation alerts.

The monitoring results are exposed through a FastAPI backend and presented using an interactive Streamlit dashboard.

**Project Type:** Machine Learning | Model Monitoring | Data Science | API Development

**Monitoring Approach:** Offline Historical Monitoring

## Problem Statement

Machine learning models can experience performance degradation when data distributions or underlying patterns change over time.

A model that performs well during initial evaluation may not maintain the same performance on later data.

This project addresses that challenge by:

- Establishing baseline model performance.
- Evaluating performance across historical time windows.
- Identifying significant reductions in F1-score.
- Detecting changes in input feature distributions.
- Comparing target distribution changes.
- Presenting monitoring results through an interactive dashboard.

## Project Objectives

- Build a machine learning model to predict hotel booking cancellations.
- Perform data cleaning and feature engineering.
- Establish baseline evaluation metrics.
- Evaluate model performance across historical periods.
- Detect potential model performance degradation.
- Identify data drift using statistical testing.
- Generate monitoring reports in JSON and CSV formats.
- Expose monitoring results through REST API endpoints.
- Visualize monitoring results using Streamlit.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Statistical Analysis | SciPy |
| Data Visualization | Matplotlib |
| Backend | FastAPI |
| Frontend Dashboard | Streamlit |
| Model Persistence | Joblib |
| Data Formats | CSV, JSON |

## Dataset Description

**Dataset:** Hotel Booking Demand Dataset

The dataset contains hotel booking information for city hotels and resort hotels.

Important features include:

- Lead time
- Arrival date information
- Number of adults, children and babies
- Length of stay
- Previous cancellations
- Special requests
- Average daily rate
- Booking cancellation status

**Target Variable:** `is_canceled`

The target variable indicates whether a hotel booking was canceled.

## Project Workflow

1. Load the hotel booking dataset.
2. Clean and preprocess the data.
3. Perform exploratory data analysis.
4. Engineer model features.
5. Train the baseline machine learning model.
6. Evaluate baseline model performance.
7. Divide historical records into evaluation windows.
8. Calculate model performance for each window.
9. Detect potential model degradation.
10. Perform statistical data drift analysis.
11. Generate JSON and CSV monitoring reports.
12. Expose monitoring results through FastAPI.
13. Visualize results using Streamlit.

## System Architecture

```text
             Hotel Booking Dataset
                       |
                       v
              Data Preprocessing
                       |
                       v
               Feature Engineering
                       |
                       v
              Machine Learning Model
                       |
                       v
             Baseline Model Evaluation
                       |
                       v
             Historical Time Windows
                       |
             +---------+---------+
             |                   |
             v                   v
       Data Drift Analysis   Performance Analysis
             |                   |
             v                   v
       Drift Report          Degradation Alerts
             |                   |
             +---------+---------+
                       |
                       v
                 JSON Reports
                       |
                       v
                  FastAPI
                       |
                       v
             Streamlit Dashboard
```

## Baseline Model Performance

The baseline model was evaluated using standard classification metrics.

| Metric | Result |
|---|---:|
| Accuracy | 76.88% |
| Precision | 70.02% |
| Recall | 75.94% |
| F1-score | 72.86% |

These results represent the recorded baseline evaluation.

## Data Drift Detection

The system compares a reference dataset with a current historical data window to identify changes in feature distributions.

The Kolmogorov-Smirnov (KS) test is used for numerical feature distribution comparisons.

### Drift Analysis Summary

| Metric | Result |
|---|---:|
| Total records | 119,390 |
| Reference records | 95,512 |
| Current records | 23,878 |
| Features checked | 18 |
| Features flagged for drift | 15 |
| P-value threshold | 0.05 |

A feature flagged by the statistical test is not automatically considered operationally important. Statistical significance should be interpreted alongside effect size, feature meaning and practical impact.

## Model Performance Degradation Detection

The system evaluates the model over historical time windows and compares each evaluation-window F1-score against the baseline F1-score.

### Monitoring Configuration

| Parameter | Value |
|---|---:|
| Baseline F1-score | 0.7286 |
| Degradation threshold | 0.05 |
| Minimum records per window | 100 |
| Historical windows evaluated | 35 |
| Degradation alerts generated | 12 |

The system identifies potential degradation when the F1-score decreases beyond the configured threshold and the minimum record requirement is satisfied.

### Example High-Severity Alerts

| Historical Month | F1-score | F1-score Drop |
|---|---:|---:|
| August 2017 | 0.2634 | 0.4652 |
| July 2017 | 0.4436 | 0.2850 |
| June 2017 | 0.5301 | 0.1985 |
| August 2016 | 0.5498 | 0.1787 |

These alerts indicate historical periods where model performance was substantially below the baseline.

## FastAPI Backend

The project uses FastAPI to expose monitoring reports through REST API endpoints.

| Endpoint | Description |
|---|---|
| `/monitoring/baseline` | Returns baseline evaluation metrics |
| `/monitoring/degradation` | Returns model degradation results and alerts |
| `/monitoring/degradation-prediction` | Returns the exploratory next-window degradation forecast |
| `/monitoring/degradation-prediction/metrics` | Returns chronological holdout metrics for the forecast model |
| `/monitoring/drift` | Returns data drift analysis |

**API Documentation:**

`http://127.0.0.1:8081/docs`

## Streamlit Dashboard

The Streamlit dashboard provides an interactive interface for exploring model monitoring results.

Dashboard sections include:

- **Overview:** Baseline performance and monitoring summary.
- **Model Performance:** Classification metrics and historical evaluation.
- **Feature Drift:** Feature distribution changes and drift statistics.
- **Degradation Alerts:** Historical performance drops, alert details and an exploratory next-window forecast.

The dashboard retrieves monitoring reports through the FastAPI backend, with local report fallback where implemented.

The next-window forecast is trained from the existing monthly evaluation report. From the project root, run:

```bash
python -m backend.app.ml.degradation.train
```

This saves the model to `models/degradation_prediction_model.joblib` and writes its holdout metrics and forecast under `reports/`. The forecast is exploratory: it uses a small chronological holdout from historical data and is not a real-time production prediction.

## Project Structure

```text
ml-model-degradation-prediction/
│
├── backend/
│   └── app/
│       ├── main.py
│       ├── api/
│       │   └── monitoring.py
│       └── ml/
│           └── degradation/
│               ├── build_dataset.py
│               ├── generate_labels.py
│               ├── predict.py
│               └── train.py
│
├── models/
│   ├── hotel_cancellation_model.joblib
│   └── degradation_prediction_model.joblib
│
├── raw_data/
│   └── hotel_bookings.csv
│
├── reports/
│   ├── baseline_metrics.json
│   ├── current_evaluation.json
│   ├── data_drift_report.json
│   ├── degradation_alerts.json
│   ├── degradation_prediction.json
│   ├── degradation_prediction_metrics.json
│   ├── time_window_metrics.csv
│   └── monthly_f1_degradation.png
│
├── notebooks/
│
├── dashboard.py
├── requirements.txt
└── README.md
```

*Update this structure if your actual folders or filenames differ.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd ml-model-degradation-prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the FastAPI Backend

Run the following command from the project root:

```bash
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8081
```

Open the API documentation:

`http://127.0.0.1:8081/docs`

### 5. Start the Streamlit Dashboard

Open a second terminal in the project root:

```bash
python -m streamlit run dashboard.py --server.port 8503
```

Open the dashboard:

`http://localhost:8503`

Keep the FastAPI terminal running while using the dashboard.

## Important Limitations

- This is an offline historical monitoring prototype, not a live production monitoring system.
- The dataset does not contain an actual booking creation timestamp. Arrival dates are used as a historical time proxy.
- Statistical significance does not necessarily indicate practical importance.
- Large sample sizes can produce small p-values even for relatively modest distribution changes.
- Multiple-testing correction is not currently implemented.
- The monitoring system does not automatically retrain or redeploy the model.
- Historical evaluation results should not be interpreted as proof of real-world future performance.

## Future Improvements

- Integrate live booking data.
- Add scheduled automated monitoring.
- Apply multiple-testing correction to drift analysis.
- Introduce configurable drift thresholds.
- Implement automated model retraining workflows.
- Add MLflow experiment tracking.
- Implement model versioning.
- Add monitoring history and alert notifications.
- Deploy the application to a cloud platform.

## Conclusion

This project demonstrates an end-to-end approach to machine learning model monitoring using historical data.

It combines baseline model evaluation, historical performance analysis, data drift detection, degradation alert generation, FastAPI backend development and Streamlit dashboard visualization.

The project provides practical experience in understanding how machine learning models can be evaluated and monitored after training.

---

**Developed as a Data Science and Machine Learning portfolio project.**
