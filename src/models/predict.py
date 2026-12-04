
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_DIR = ARTIFACTS_DIR / "models"


# ============================================================
# SENSOR CONFIGURATION
# ============================================================

SENSOR_COLUMNS = [
    f"sensor_{i}"
    for i in range(1, 22)
]


# ============================================================
# LAZY-LOADED ARTIFACTS
# ============================================================

FEATURE_NAMES = None
PREPROCESSOR = None
FINAL_RUL_MODEL = None
ANOMALY_MODEL = None


# ============================================================
# FEATURE NAMES
# ============================================================

def get_feature_names():

    global FEATURE_NAMES

    if FEATURE_NAMES is not None:
        return FEATURE_NAMES

    feature_names_path = (
        ARTIFACTS_DIR / "feature_names.json"
    )

    if feature_names_path.exists():

        with open(feature_names_path, "r") as file:
            FEATURE_NAMES = json.load(file)

    else:

        FEATURE_NAMES = [
            "cycle",
            "setting_1",
            "setting_2",
            "setting_3"
        ]

        FEATURE_NAMES.extend(SENSOR_COLUMNS)

        for sensor in SENSOR_COLUMNS:
            FEATURE_NAMES.append(
                f"{sensor}_rolling_mean"
            )

        for sensor in SENSOR_COLUMNS:
            FEATURE_NAMES.append(
                f"{sensor}_rolling_std"
            )

        for sensor in SENSOR_COLUMNS:
            FEATURE_NAMES.append(
                f"{sensor}_diff"
            )

    return FEATURE_NAMES


# ============================================================
# LOAD TRAINED ARTIFACTS
# ============================================================

def load_prediction_artifacts():

    global PREPROCESSOR
    global FINAL_RUL_MODEL
    global ANOMALY_MODEL

    if (
        PREPROCESSOR is not None
        and FINAL_RUL_MODEL is not None
        and ANOMALY_MODEL is not None
    ):
        return

    preprocessor_path = (
        ARTIFACTS_DIR / "preprocessor.joblib"
    )

    final_model_path = (
        MODEL_DIR / "predictx_final_rul_model.joblib"
    )

    anomaly_model_path = (
        MODEL_DIR / "isolation_forest_anomaly.joblib"
    )

    # Check local preprocessor
    if not preprocessor_path.exists():

        raise FileNotFoundError(
            "Required artifact is missing: "
            "artifacts/preprocessor.joblib"
        )

    # Download final RUL model if not available locally
    if not final_model_path.exists():

        final_model_path = Path(
            hf_hub_download(
                repo_id="tulip27/predictx-rul-model",
                filename="predictx_final_rul_model.joblib"
            )
        )

    # Download anomaly model if not available locally
    if not anomaly_model_path.exists():

        anomaly_model_path = Path(
            hf_hub_download(
                repo_id="tulip27/predictx-rul-model",
                filename="isolation_forest_anomaly.joblib"
            )
        )

    PREPROCESSOR = joblib.load(
        preprocessor_path
    )

    FINAL_RUL_MODEL = joblib.load(
        final_model_path
    )

    ANOMALY_MODEL = joblib.load(
        anomaly_model_path
    )


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def create_prediction_features(
    input_df,
    rolling_window=5
):

    df = input_df.copy()

    df = (
        df
        .sort_values(
            ["engine_id", "cycle"]
        )
        .reset_index(drop=True)
    )

    for sensor in SENSOR_COLUMNS:

        df[
            f"{sensor}_rolling_mean"
        ] = (
            df
            .groupby("engine_id")[sensor]
            .transform(
                lambda x: x.rolling(
                    window=rolling_window,
                    min_periods=1
                ).mean()
            )
        )

        df[
            f"{sensor}_rolling_std"
        ] = (
            df
            .groupby("engine_id")[sensor]
            .transform(
                lambda x: x.rolling(
                    window=rolling_window,
                    min_periods=1
                ).std()
            )
        )

    for sensor in SENSOR_COLUMNS:

        df[
            f"{sensor}_diff"
        ] = (
            df
            .groupby("engine_id")[sensor]
            .diff()
        )

    feature_names = get_feature_names()

    return df[feature_names].copy()


# ============================================================
# EQUIPMENT HEALTH PREDICTION
# ============================================================

def predict_equipment_health(
    input_df,
    rul_cap=125
):

    load_prediction_artifacts()

    feature_df = create_prediction_features(
        input_df
    )

    # Match the exact feature order used during training
    expected_features = getattr(
        PREPROCESSOR,
        "feature_names_in_",
        None
    )

    if expected_features is not None:

        missing_features = (
            set(expected_features)
            - set(feature_df.columns)
        )

        if missing_features:

            raise ValueError(
                "Missing required features: "
                f"{sorted(missing_features)}"
            )

        feature_df = feature_df.loc[
            :, expected_features
        ]

    X_processed = PREPROCESSOR.transform(
        feature_df
    )

    # RUL prediction
    rul_prediction = FINAL_RUL_MODEL.predict(
        X_processed
    )

    rul_prediction = np.clip(
        rul_prediction,
        0,
        rul_cap
    )

    # Anomaly detection
    anomaly_labels = ANOMALY_MODEL.predict(
        X_processed
    )

    anomaly_scores = (
        -ANOMALY_MODEL.decision_function(
            X_processed
        )
    )

    # Build prediction results
    result = input_df[
        ["engine_id", "cycle"]
    ].copy()

    result["Predicted_RUL"] = rul_prediction

    result["Anomaly_Flag"] = (
        anomaly_labels == -1
    ).astype(int)

    result["Anomaly_Score"] = anomaly_scores

    # Risk classification
    def classify_risk(row):

        if row["Predicted_RUL"] <= 20:
            return "Critical"

        elif (
            row["Predicted_RUL"] <= 50
            or row["Anomaly_Flag"] == 1
        ):
            return "Warning"

        else:
            return "Healthy"

    result["Risk_Level"] = result.apply(
        classify_risk,
        axis=1
    )

    return result
