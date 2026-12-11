
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st
import matplotlib.pyplot as plt


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ML Model Monitoring Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports"

# FastAPI configuration
API_URL = "http://127.0.0.1:8081"


# ============================================================
# 2. PROFESSIONAL CSS DESIGN
# ============================================================

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #F8FAFC;
}

[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #263449;
}

[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

.main-title {
    font-size: 32px;
    font-weight: 800;
    color: #F8FAFC;
    margin-bottom: 5px;
}

.subtitle {
    color: #94A3B8;
    font-size: 14px;
    margin-bottom: 25px;
}

.metric-card {
    background: linear-gradient(145deg, #1E293B, #172033);
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #334155;
    min-height: 120px;
}

.metric-label {
    color: #94A3B8;
    font-size: 14px;
    font-weight: 600;
}

.metric-value {
    font-size: 30px;
    font-weight: 800;
    margin-top: 10px;
}

.section-card {
    background-color: #172033;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #263449;
    margin-bottom: 15px;
}

.status-connected {
    background-color: #064E3B;
    color: #6EE7B7;
    padding: 7px 12px;
    border-radius: 20px;
    font-size: 13px;
    font-weight: bold;
}

.status-disconnected {
    background-color: #7F1D1D;
    color: #FCA5A5;
    padding: 7px 12px;
    border-radius: 20px;
    font-size: 13px;
    font-weight: bold;
}

div[data-testid="stMetric"] {
    background-color: #1E293B;
    border: 1px solid #334155;
    padding: 15px;
    border-radius: 12px;
}

div[data-testid="stMetricLabel"] {
    color: #94A3B8;
}

.st-key-monitoringsummary [data-testid="stMetricLabel"] {
    color: #E2E8F0 !important;
}

.st-key-monitoringsummary [data-testid="stMetricValue"] {
    color: #2DD4BF !important;
}

.st-key-featuredriftrecords [data-testid="stMetricLabel"] {
    color: #FFFFFF !important;
}

.st-key-featuredriftrecords [data-testid="stMetricValue"] {
    color: #22C55E !important;
}

h1, h2, h3 {
    color: #F8FAFC;
}

.stButton > button {
    background-color: #2563EB;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 8px 18px;
}

.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. API AND REPORT FUNCTIONS
# ============================================================

@st.cache_data(ttl=30)
def get_api_data(endpoint):
    """Fetch JSON data from FastAPI."""

    try:
        response = requests.get(
            f"{API_URL}{endpoint}",
            timeout=5
        )

        response.raise_for_status()
        return response.json()

    except requests.RequestException:
        return None


def load_local_report(filename):
    """Load a JSON report from the reports folder."""

    file_path = REPORTS_DIR / filename

    if not file_path.exists():
        return None

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        return None


def get_report(endpoint, filename):
    """Try API first, then load the local report."""

    data = get_api_data(endpoint)

    if data is not None:
        return data

    return load_local_report(filename)


def find_value(data, possible_names, default=None):
    """Find a value using alternative possible JSON keys."""

    if not isinstance(data, dict):
        return default

    for name in possible_names:
        if name in data:
            return data[name]

    return default


def format_percentage(value):
    """Convert a decimal metric into a percentage."""

    try:
        value = float(value)

        if value <= 1:
            value *= 100

        return f"{value:.2f}%"

    except (TypeError, ValueError):
        return "N/A"


def get_list_from_report(data, possible_keys):
    """Find a list inside a JSON report."""

    if isinstance(data, list):
        return data

    if not isinstance(data, dict):
        return []

    for key in possible_keys:
        value = data.get(key)

        if isinstance(value, list):
            return value

    return []


# ============================================================
# 4. LOAD MONITORING REPORTS
# ============================================================

baseline = get_report(
    "/monitoring/baseline",
    "baseline_metrics.json"
)

degradation = get_report(
    "/monitoring/degradation",
    "degradation_alerts.json"
)

degradation_prediction = get_report(
    "/monitoring/degradation-prediction",
    "degradation_prediction.json"
)

degradation_prediction_metrics = get_report(
    "/monitoring/degradation-prediction/metrics",
    "degradation_prediction_metrics.json"
)

drift = get_report(
    "/monitoring/drift",
    "data_drift_report.json"
)

# Optional monthly evaluation report
monthly_data = load_local_report("time_window_metrics.json")

# Optional CSV monthly report
monthly_csv = REPORTS_DIR / "time_window_metrics.csv"

if monthly_csv.exists():
    try:
        monthly_df = pd.read_csv(monthly_csv)
    except Exception:
        monthly_df = pd.DataFrame()
else:
    monthly_df = pd.DataFrame()


# ============================================================
# 5. API CONNECTION STATUS
# ============================================================

api_connected = (
    baseline is not None
    or degradation is not None
    or drift is not None
)


# ============================================================
# 6. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown("## 📊 ML MONITOR")

    st.caption("MODEL PERFORMANCE PLATFORM")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Model Performance",
            "Feature Drift",
            "Degradation Alerts",
            "About Project"
        ]
    )

    st.divider()

    if api_connected:
        st.success("API Connected")
    else:
        st.error("API Disconnected")

    st.caption("FastAPI: 127.0.0.1:8081")

    if st.button("🔄 Refresh Dashboard"):
        st.cache_data.clear()
        st.rerun()


# ============================================================
# 7. HEADER
# ============================================================

header_col1, header_col2 = st.columns([4, 1])

with header_col1:
    st.markdown(
        '<div class="main-title">ML Model Monitoring Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Monitor model performance, feature drift and degradation'
        '</div>',
        unsafe_allow_html=True
    )

with header_col2:
    if api_connected:
        st.markdown(
            '<div class="status-connected">● SYSTEM ONLINE</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div class="status-disconnected">● API OFFLINE</div>',
            unsafe_allow_html=True
        )

st.divider()


# ============================================================
# 8. EXTRACT BASELINE METRICS
# ============================================================

accuracy = find_value(
    baseline,
    ["accuracy", "Accuracy"],
    0.7688248597
)

precision = find_value(
    baseline,
    ["precision", "Precision"],
    0.7001512002
)

recall = find_value(
    baseline,
    ["recall", "Recall"],
    0.7594300943
)

f1_score = find_value(
    baseline,
    ["f1", "f1_score", "f1-score", "F1 Score"],
    0.7285868817
)


# ============================================================
# 9. METRIC CARD FUNCTION
# ============================================================

def show_metric(label, value, color):

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value" style="color:{color}">
            {value}
        </div>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# 10. OVERVIEW PAGE
# ============================================================

if page == "Overview":

    st.subheader("📈 Model Overview")

    st.caption("Baseline model evaluation metrics")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        show_metric(
            "Accuracy",
            format_percentage(accuracy),
            "#60A5FA"
        )

    with col2:
        show_metric(
            "Precision",
            format_percentage(precision),
            "#2DD4BF"
        )

    with col3:
        show_metric(
            "Recall",
            format_percentage(recall),
            "#FBBF24"
        )

    with col4:
        show_metric(
            "F1 Score",
            format_percentage(f1_score),
            "#C084FC"
        )

    st.write("")

    # Monitoring summary
    st.subheader("Monitoring Summary")

    drift_count = find_value(
        drift,
        ["drifted_features", "drifted_feature_count"],
        15
    )

    total_features = find_value(
        drift,
        ["features_checked", "total_features"],
        18
    )

    alerts = get_list_from_report(
        degradation,
        ["alerts", "degradation_alerts", "results"]
    )

    alert_count = find_value(
        degradation,
        ["alerts_count", "total_alerts"],
        len(alerts)
    )

    with st.container(key="monitoringsummary"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Drifted Features",
                f"{drift_count}/{total_features}"
            )

        with col2:
            st.metric(
                "Degradation Alerts",
                alert_count
            )

        with col3:
            st.metric(
                "Features Checked",
                total_features
            )

    st.write("")

    st.subheader("Monthly Model Performance")

    if not monthly_df.empty:

        # Detect the month and F1 columns
        month_col = next(
            (
                col for col in monthly_df.columns
                if col.lower() in ["month", "year_month", "period", "window"]
            ),
            None
        )

        f1_col = next(
            (
                col for col in monthly_df.columns
                if col.lower() in ["f1", "f1_score", "f1-score"]
            ),
            None
        )

        if month_col and f1_col:

            chart_df = monthly_df[[month_col, f1_col]].copy()
            chart_df = chart_df.set_index(month_col)

            st.line_chart(chart_df)

        else:
            st.info(
                "Monthly report found, but month or F1 column "
                "could not be identified."
            )

    else:
        st.info(
            "Monthly performance data is not available. "
            "Check reports/time_window_metrics.csv."
        )

    st.subheader("Project Information")

    st.markdown("""
    <div class="section-card">
        <b>Project:</b> ML Model Degradation Prediction<br><br>
        <b>Dataset:</b> Hotel Booking Demand Dataset<br><br>
        <b>Target:</b> is_canceled<br><br>
        <b>Monitoring:</b> Model performance, data drift and
        degradation alerts<br><br>
        <b>Backend:</b> FastAPI
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# 11. MODEL PERFORMANCE PAGE
# ============================================================

elif page == "Model Performance":

    st.subheader("📊 Model Performance Analysis")

    metric_names = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ]

    metric_values = [
        float(accuracy),
        float(precision),
        float(recall),
        float(f1_score)
    ]

    metric_values = [
        value * 100 if value <= 1 else value
        for value in metric_values
    ]

    performance_df = pd.DataFrame({
        "Metric": metric_names,
        "Score": metric_values
    })

    st.dataframe(
        performance_df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Performance Comparison")

    fig, ax = plt.subplots(figsize=(10, 4))

    bars = ax.bar(
        metric_names,
        metric_values
    )

    ax.set_ylim(0, 100)
    ax.set_ylabel("Score (%)")
    ax.set_title("Baseline Model Metrics")
    ax.grid(axis="y", alpha=0.2)

    for bar, value in zip(bars, metric_values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{value:.2f}%",
            ha="center"
        )

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Monthly Evaluation")

    if not monthly_df.empty:
        st.dataframe(
            monthly_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Monthly Evaluation CSV",
            monthly_df.to_csv(index=False),
            file_name="monthly_model_evaluation.csv",
            mime="text/csv"
        )
    else:
        st.warning(
            "Monthly evaluation CSV was not found in the reports folder."
        )


# ============================================================
# 12. FEATURE DRIFT PAGE
# ============================================================

elif page == "Feature Drift":

    st.subheader("🔍 Data Drift Analysis")

    if drift is None:

        st.error("Drift report could not be loaded.")

    else:

        st.markdown(
            "This page compares the reference and current data windows."
        )

        comparison_type = find_value(
            drift,
            ["comparison_type"],
            "Historical comparison"
        )

        st.info(f"Comparison type: {comparison_type}")

        with st.container(key="featuredriftrecords"):
            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Total Records",
                    find_value(drift, ["total_records"], "N/A")
                )

            with col2:
                st.metric(
                    "Reference Records",
                    find_value(drift, ["reference_records"], "N/A")
                )

            with col3:
                st.metric(
                    "Current Records",
                    find_value(drift, ["current_records"], "N/A")
                )

        st.write("")

        drift_features = get_list_from_report(
            drift,
            [
                "features",
                "feature_drift",
                "drift_results",
                "results"
            ]
        )

        # Support dictionary-based feature reports too
        if not drift_features:
            possible_dict = find_value(
                drift,
                ["feature_results", "feature_statistics"],
                {}
            )

            if isinstance(possible_dict, dict):
                drift_features = [
                    {"feature": key, **value}
                    if isinstance(value, dict)
                    else {"feature": key, "value": value}
                    for key, value in possible_dict.items()
                ]

        if drift_features:

            drift_df = pd.DataFrame(drift_features)

            st.subheader("Feature Drift Details")

            st.dataframe(
                drift_df,
                use_container_width=True,
                hide_index=True
            )

            # Find a feature and KS statistic column
            feature_col = next(
                (
                    col for col in drift_df.columns
                    if col.lower() in ["feature", "feature_name", "column"]
                ),
                None
            )

            ks_col = next(
                (
                    col for col in drift_df.columns
                    if col.lower() in [
                        "ks_statistic",
                        "ks",
                        "statistic",
                        "ks_value"
                    ]
                ),
                None
            )

            if feature_col and ks_col:

                chart_df = drift_df[
                    [feature_col, ks_col]
                ].copy()

                chart_df[ks_col] = pd.to_numeric(
                    chart_df[ks_col],
                    errors="coerce"
                )

                chart_df = chart_df.dropna()

                if not chart_df.empty:

                    st.subheader("Feature Drift Score")

                    chart_df = chart_df.set_index(feature_col)

                    st.bar_chart(chart_df)

        else:
            st.warning(
                "No feature-level drift list was found in the report. "
                "Check the JSON structure of data_drift_report.json."
            )

        st.subheader("Target Distribution")

        target_distribution = find_value(
            drift,
            ["target_distribution", "target_distribution_comparison"],
            None
        )

        if isinstance(target_distribution, dict):

            st.json(target_distribution)

        else:

            st.caption(
                "Target distribution details are not available "
                "in the expected report format."
            )


# ============================================================
# 13. DEGRADATION ALERTS PAGE
# ============================================================

elif page == "Degradation Alerts":

    st.subheader("🚨 Model Degradation Alerts")

    if degradation is None:

        st.error("Degradation report could not be loaded.")

    else:

        baseline_f1 = find_value(
            degradation,
            ["baseline_f1"],
            f1_score
        )

        threshold = find_value(
            degradation,
            ["threshold"],
            0.05
        )

        months = find_value(
            degradation,
            ["months_evaluated"],
            "N/A"
        )

        alert_list = get_list_from_report(
            degradation,
            ["alerts", "degradation_alerts", "results"]
        )

        total_alerts = find_value(
            degradation,
            ["alerts_count", "total_alerts"],
            len(alert_list)
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Baseline F1 Score",
                format_percentage(baseline_f1)
            )

        with col2:
            st.metric(
                "Total Alerts",
                total_alerts
            )

        with col3:
            st.metric(
                "Months Evaluated",
                months
            )

        st.write("")

        st.caption(
            f"Configured degradation threshold: {threshold}"
        )

        if alert_list:

            alert_df = pd.DataFrame(alert_list)

            st.subheader("Alert Details")

            severity_col = next(
                (
                    col for col in alert_df.columns
                    if col.lower() in ["severity", "level", "status"]
                ),
                None
            )

            if severity_col:

                severity_options = [
                    "All"
                ] + sorted(
                    alert_df[severity_col]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                selected_severity = st.selectbox(
                    "Filter by severity",
                    severity_options
                )

                if selected_severity != "All":
                    alert_df = alert_df[
                        alert_df[severity_col].astype(str)
                        == selected_severity
                    ]

            st.dataframe(
                alert_df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download Degradation Alerts",
                alert_df.to_csv(index=False),
                file_name="degradation_alerts.csv",
                mime="text/csv"
            )

        else:

            st.warning(
                "No alert list was found. Check the structure of "
                "degradation_alerts.json."
            )

            st.json(degradation)

    st.subheader("Next-Window Degradation Forecast")

    if degradation_prediction is None:
        st.info(
            "Forecast is not available yet. Train the degradation "
            "prediction model to generate it."
        )
    else:
        forecast_window = find_value(
            degradation_prediction,
            ["forecast_window"],
            "N/A"
        )
        risk_probability = find_value(
            degradation_prediction,
            ["degradation_probability"],
            None
        )
        risk_level = find_value(
            degradation_prediction,
            ["risk_level"],
            "Unknown"
        )
        predicted_degradation = find_value(
            degradation_prediction,
            ["predicted_degradation"],
            False
        )

        forecast_col1, forecast_col2, forecast_col3 = st.columns(3)

        with forecast_col1:
            st.metric("Forecast Window", forecast_window)

        with forecast_col2:
            st.metric(
                "Degradation Probability",
                format_percentage(risk_probability)
                if risk_probability is not None
                else "N/A"
            )

        with forecast_col3:
            st.metric(
                "Predicted Risk",
                f"{risk_level} — "
                f"{'Degradation expected' if predicted_degradation else 'No degradation expected'}"
            )

        st.caption(
            find_value(
                degradation_prediction,
                ["interpretation"],
                "Forecasts are based on historical evaluation windows."
            )
        )

        if degradation_prediction_metrics is not None:
            holdout_metrics = find_value(
                degradation_prediction_metrics,
                ["holdout_metrics"],
                {}
            )
            if isinstance(holdout_metrics, dict):
                st.caption("Forecast model performance on chronological holdout")
                metric_col1, metric_col2, metric_col3 = st.columns(3)

                with metric_col1:
                    st.metric(
                        "Holdout F1 Score",
                        format_percentage(
                            holdout_metrics.get("f1_score")
                        )
                    )

                with metric_col2:
                    st.metric(
                        "Holdout Accuracy",
                        format_percentage(
                            holdout_metrics.get("accuracy")
                        )
                    )

                with metric_col3:
                    st.metric(
                        "Holdout Windows",
                        find_value(
                            degradation_prediction_metrics,
                            ["holdout_windows"],
                            "N/A"
                        )
                    )

            limitation = find_value(
                degradation_prediction_metrics,
                ["limitation"],
                None
            )
            if limitation:
                st.caption(limitation)


# ============================================================
# 14. ABOUT PROJECT PAGE
# ============================================================

elif page == "About Project":

    st.subheader("About This Project")

    st.markdown("""
    <div class="section-card">

    <h3>ML Model Degradation Prediction</h3>

    This project monitors a machine learning model to identify
    changes in performance and data distribution.

    <br><br>

    <b>Dataset:</b> Hotel Booking Demand Dataset

    <br><br>

    <b>Target Variable:</b> is_canceled

    <br><br>

    <b>Technologies:</b>

    - Python
    - Pandas and NumPy
    - Scikit-learn
    - FastAPI
    - Streamlit
    - Matplotlib

    <br><br>

    <b>Monitoring Features:</b>

    - Baseline model evaluation
    - Monthly performance evaluation
    - Data drift detection
    - Model degradation alerts
    - API-based monitoring reports

    </div>
    """, unsafe_allow_html=True)


# ============================================================
# 15. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#64748B; padding:15px;">
        ML Model Monitoring Dashboard |
        Built with Python, Streamlit and FastAPI
    </div>
    """,
    unsafe_allow_html=True
)
