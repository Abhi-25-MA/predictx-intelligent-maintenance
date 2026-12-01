import json
from pathlib import Path

import pandas as pd
import streamlit as st


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MONITORING_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "monitoring"
)

DRIFT_PATH = (
    MONITORING_DIR
    / "data_drift_results.csv"
)

REPORT_PATH = (
    MONITORING_DIR
    / "monitoring_report.json"
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="PredictX - Model Monitoring",
    page_icon="📊",
    layout="wide"
)


# ============================================================
# HEADER
# ============================================================

st.title("📊 PredictX Model Monitoring")

st.subheader(
    "Data Drift, Model Performance & Anomaly Monitoring"
)

st.write(
    "Monitoring dashboard for the PredictX predictive "
    "maintenance pipeline."
)

st.divider()


# ============================================================
# CHECK MONITORING ARTIFACTS
# ============================================================

if not DRIFT_PATH.exists():

    st.error(
        "Data drift results were not found. "
        "Run monitoring/monitoring.py first."
    )

    st.stop()


if not REPORT_PATH.exists():

    st.error(
        "Monitoring report was not found. "
        "Run monitoring/monitoring.py first."
    )

    st.stop()


# ============================================================
# LOAD DATA
# ============================================================

drift_df = pd.read_csv(
    DRIFT_PATH
)

with open(
    REPORT_PATH,
    "r"
) as file:

    report = json.load(file)


# ============================================================
# DATA DRIFT METRICS
# ============================================================

data_drift = report.get(
    "data_drift",
    {}
)

drifted_features = int(
    data_drift.get(
        "drifted_features",
        0
    )
)

total_features = int(
    data_drift.get(
        "total_features",
        len(drift_df)
    )
)

drift_percentage = float(
    data_drift.get(
        "drift_percentage",
        0
    )
)


# ============================================================
# MODEL PERFORMANCE
# ============================================================

model_performance = report.get(
    "model_performance",
    {}
)

mae = float(
    model_performance.get(
        "MAE",
        0
    )
)

rmse = float(
    model_performance.get(
        "RMSE",
        0
    )
)

r2 = float(
    model_performance.get(
        "R2",
        0
    )
)


# ============================================================
# ANOMALY MONITORING
# ============================================================

anomaly_monitoring = report.get(
    "anomaly_monitoring",
    {}
)

total_observations = int(
    anomaly_monitoring.get(
        "total_observations",
        0
    )
)


# ------------------------------------------------------------
# Anomaly rate
# ------------------------------------------------------------

anomaly_rate = float(
    anomaly_monitoring.get(
        "anomaly_rate",
        0
    )
)

# Some reports store the rate as:
# 0.0474 = 4.74%
#
# Others may store:
# 4.74 = 4.74%

if anomaly_rate <= 1:

    anomaly_rate *= 100


# ------------------------------------------------------------
# Anomaly count
# ------------------------------------------------------------

anomalies_detected = anomaly_monitoring.get(
    "anomalies_detected",
    anomaly_monitoring.get(
        "anomalies",
        None
    )
)

# If the report does not explicitly contain the
# anomaly count, calculate it from the total number
# of observations and the anomaly percentage.

if anomalies_detected is None:

    anomalies_detected = round(
        total_observations
        * anomaly_rate
        / 100
    )

anomalies_detected = int(
    anomalies_detected
)


# ============================================================
# PREDICTION STATISTICS
# ============================================================

prediction_statistics = report.get(
    "prediction_statistics",
    {}
)

prediction_mean = float(
    prediction_statistics.get(
        "mean",
        0
    )
)

prediction_median = float(
    prediction_statistics.get(
        "median",
        0
    )
)

prediction_std = float(
    prediction_statistics.get(
        "std",
        0
    )
)

prediction_min = float(
    prediction_statistics.get(
        "minimum",
        0
    )
)

prediction_max = float(
    prediction_statistics.get(
        "maximum",
        0
    )
)


# ============================================================
# BEST MODEL
# ============================================================

best_model = report.get(
    "best_model",
    "Unknown"
)


# ============================================================
# MONITORING OVERVIEW
# ============================================================

st.subheader(
    "Monitoring Overview"
)

col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "Best Model",
        best_model
    )


with col2:

    st.metric(
        "MAE",
        f"{mae:.4f}"
    )


with col3:

    st.metric(
        "R²",
        f"{r2:.4f}"
    )


with col4:

    st.metric(
        "Anomaly Rate",
        f"{anomaly_rate:.2f}%"
    )


st.divider()


# ============================================================
# DATA DRIFT
# ============================================================

st.subheader(
    "🔄 Data Drift"
)

col1, col2, col3 = st.columns(3)


with col1:

    st.metric(
        "Drifted Features",
        f"{drifted_features}/{total_features}"
    )


with col2:

    st.metric(
        "Drift Percentage",
        f"{drift_percentage:.2f}%"
    )


with col3:

    if drift_percentage >= 30:

        st.warning(
            "Significant drift detected"
        )

    else:

        st.success(
            "Drift within monitoring threshold"
        )


# ============================================================
# DRIFT TABLE
# ============================================================

st.write(
    "Feature-level drift results"
)

st.dataframe(
    drift_df,
    use_container_width=True,
    height=350
)


# ============================================================
# DRIFT VISUALIZATION
# ============================================================

if "drift_detected" in drift_df.columns:

    drift_counts = (
        drift_df["drift_detected"]
        .value_counts()
        .rename(
            index={
                0: "Stable",
                1: "Drifted"
            }
        )
        .to_frame("Features")
    )

    st.bar_chart(
        drift_counts
    )


st.divider()


# ============================================================
# MODEL PERFORMANCE
# ============================================================

st.subheader(
    "🎯 Model Performance"
)

col1, col2, col3 = st.columns(3)


with col1:

    st.metric(
        "MAE",
        f"{mae:.4f}"
    )


with col2:

    st.metric(
        "RMSE",
        f"{rmse:.4f}"
    )


with col3:

    st.metric(
        "R²",
        f"{r2:.4f}"
    )


st.write(
    "The current monitoring report evaluates the selected "
    "PredictX RUL model on the validation dataset."
)


st.divider()


# ============================================================
# ANOMALY MONITORING
# ============================================================

st.subheader(
    "🚨 Anomaly Monitoring"
)

col1, col2, col3 = st.columns(3)


with col1:

    st.metric(
        "Total Observations",
        f"{total_observations:,}"
    )


with col2:

    st.metric(
        "Anomalies Detected",
        f"{anomalies_detected:,}"
    )


with col3:

    st.metric(
        "Anomaly Rate",
        f"{anomaly_rate:.2f}%"
    )


# ============================================================
# ANOMALY STATUS
# ============================================================

if anomaly_rate >= 5:

    st.warning(
        "Elevated anomaly rate detected. "
        "Further investigation may be required."
    )

else:

    st.success(
        "Anomaly rate is currently below the "
        "5% monitoring threshold."
    )


st.divider()


# ============================================================
# PREDICTION STATISTICS
# ============================================================

st.subheader(
    "📈 Prediction Statistics"
)

col1, col2, col3, col4, col5 = st.columns(5)


with col1:

    st.metric(
        "Mean",
        f"{prediction_mean:.2f}"
    )


with col2:

    st.metric(
        "Median",
        f"{prediction_median:.2f}"
    )


with col3:

    st.metric(
        "Std Dev",
        f"{prediction_std:.2f}"
    )


with col4:

    st.metric(
        "Minimum",
        f"{prediction_min:.2f}"
    )


with col5:

    st.metric(
        "Maximum",
        f"{prediction_max:.2f}"
    )


# ============================================================
# PREDICTION DISTRIBUTION
# ============================================================

prediction_distribution = pd.DataFrame(
    {
        "Statistic": [
            "Mean",
            "Median",
            "Minimum",
            "Maximum"
        ],
        "RUL": [
            prediction_mean,
            prediction_median,
            prediction_min,
            prediction_max
        ]
    }
)

st.bar_chart(
    prediction_distribution.set_index(
        "Statistic"
    )
)


st.divider()


# ============================================================
# OVERALL MONITORING STATUS
# ============================================================

st.subheader(
    "🩺 Overall Monitoring Status"
)

if (
    drift_percentage >= 30
    or anomaly_rate >= 5
):

    st.warning(
        "⚠️ Monitoring attention recommended. "
        "One or more monitoring indicators have "
        "crossed the configured thresholds."
    )

else:

    st.success(
        "✅ Monitoring indicators are currently "
        "within configured thresholds."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "PredictX | ML Monitoring Dashboard | "
    "NASA C-MAPSS FD001 demonstration dataset"
)