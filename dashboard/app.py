import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Add project root to Python's import path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# PROJECT PATHS
# ============================================================

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "CMAPSSData"
    / "test_FD001.txt"
)

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


# ============================================================
# IMPORT PREDICTION PIPELINE
# ============================================================

from src.models.predict import predict_equipment_health


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="PredictX - Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_test_data():

    columns = (
        ["engine_id", "cycle"]
        + [f"setting_{i}" for i in range(1, 4)]
        + [f"sensor_{i}" for i in range(1, 22)]
    )

    df = pd.read_csv(
        DATA_PATH,
        sep=r"\s+",
        header=None,
        names=columns
    )

    return df


@st.cache_data
def load_feature_importance():

    path = (
        ARTIFACTS_DIR
        / "xgboost_feature_importance.csv"
    )

    if path.exists():
        return pd.read_csv(path)

    return pd.DataFrame()


# ============================================================
# LOAD DATA
# ============================================================

try:

    test_df = load_test_data()

except Exception as e:

    st.error(
        f"Unable to load NASA FD001 dataset: {e}"
    )

    st.stop()


# ============================================================
# HEADER
# ============================================================

st.title("⚙️ PredictX")

st.subheader(
    "Intelligent Predictive Maintenance Dashboard"
)

st.write(
    "Predict equipment Remaining Useful Life (RUL), "
    "detect abnormal sensor behaviour, and assess "
    "equipment risk using the PredictX ML pipeline."
)

st.divider()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("⚙️ Equipment Selection")

engine_ids = sorted(
    test_df["engine_id"].unique()
)

selected_engine = st.sidebar.selectbox(
    "Select Engine",
    engine_ids
)


engine_df = (
    test_df[
        test_df["engine_id"] == selected_engine
    ]
    .copy()
    .sort_values("cycle")
    .reset_index(drop=True)
)


st.sidebar.write(
    f"Total cycles: **{len(engine_df)}**"
)


# ============================================================
# RUN PREDICTION
# ============================================================

try:

    prediction_df = predict_equipment_health(
        engine_df
    )

except Exception as e:

    st.error(
        f"Prediction failed: {e}"
    )

    st.stop()


# ============================================================
# LATEST PREDICTION
# ============================================================

latest_prediction = prediction_df.iloc[-1]

predicted_rul = float(
    latest_prediction["Predicted_RUL"]
)

anomaly_flag = int(
    latest_prediction["Anomaly_Flag"]
)

anomaly_score = float(
    latest_prediction["Anomaly_Score"]
)

risk_level = str(
    latest_prediction["Risk_Level"]
)

latest_cycle = int(
    latest_prediction["cycle"]
)


# ============================================================
# TOP METRICS
# ============================================================

st.subheader("Equipment Health")

col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "Predicted RUL",
        f"{predicted_rul:.1f} cycles"
    )


with col2:

    st.metric(
        "Risk Level",
        risk_level
    )


with col3:

    anomaly_text = (
        "Detected"
        if anomaly_flag == 1
        else "Normal"
    )

    st.metric(
        "Anomaly Status",
        anomaly_text
    )


with col4:

    st.metric(
        "Current Cycle",
        latest_cycle
    )


st.divider()


# ============================================================
# RISK MESSAGE
# ============================================================

if risk_level == "Critical":

    st.error(
        "🚨 Critical equipment condition detected. "
        "Immediate inspection is recommended."
    )

elif risk_level == "Warning":

    st.warning(
        "⚠️ Warning condition detected. "
        "The equipment should be monitored closely."
    )

else:

    st.success(
        "✅ Equipment currently appears healthy "
        "according to the PredictX model."
    )


# ============================================================
# RUL PREDICTION HISTORY
# ============================================================

st.subheader(
    "RUL Prediction Across Operating Cycles"
)

rul_chart = prediction_df[
    ["cycle", "Predicted_RUL"]
].set_index("cycle")

st.line_chart(
    rul_chart
)


# ============================================================
# SENSOR TREND
# ============================================================

st.subheader(
    "Sensor Trend Analysis"
)

sensor_columns = [
    f"sensor_{i}"
    for i in range(1, 22)
]

selected_sensor = st.selectbox(
    "Select Sensor",
    sensor_columns
)

sensor_chart = engine_df[
    ["cycle", selected_sensor]
].set_index("cycle")

st.line_chart(
    sensor_chart
)


# ============================================================
# ANOMALY ANALYSIS
# ============================================================

st.subheader(
    "Anomaly Detection"
)

anomaly_chart = prediction_df[
    ["cycle", "Anomaly_Score"]
].set_index("cycle")

st.line_chart(
    anomaly_chart
)


anomaly_count = int(
    prediction_df["Anomaly_Flag"].sum()
)

st.write(
    f"Anomalous observations detected: "
    f"**{anomaly_count}** out of "
    f"**{len(prediction_df)}** cycles."
)


# ============================================================
# PREDICTION TABLE
# ============================================================

st.subheader(
    "Prediction History"
)

display_df = prediction_df[
    [
        "engine_id",
        "cycle",
        "Predicted_RUL",
        "Anomaly_Flag",
        "Anomaly_Score",
        "Risk_Level"
    ]
].copy()

display_df["Predicted_RUL"] = (
    display_df["Predicted_RUL"].round(2)
)

display_df["Anomaly_Score"] = (
    display_df["Anomaly_Score"].round(4)
)

st.dataframe(
    display_df,
    use_container_width=True,
    height=350
)


# ============================================================
# MODEL FEATURE IMPORTANCE
# ============================================================

st.subheader(
    "Model Feature Importance"
)

st.caption(
    "Global XGBoost feature importance from the trained "
    "PredictX model. This shows which engineered features "
    "were important to the model overall; it is not a "
    "per-cycle explanation."
)

importance_df = load_feature_importance()

if not importance_df.empty:

    top_features = (
        importance_df
        .head(10)
        .copy()
    )

    top_features = top_features.sort_values(
        "Importance",
        ascending=True
    )

    st.bar_chart(
        top_features.set_index("Feature")[
            ["Importance"]
        ]
    )

else:

    st.info(
        "Feature importance artifact was not found."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "PredictX | Intelligent Predictive Maintenance | "
    "NASA C-MAPSS FD001 demonstration dataset"
)