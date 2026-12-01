
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_DIR = ARTIFACTS_DIR / "models"


with open(
    ARTIFACTS_DIR / "feature_names.json",
    "r"
) as f:
    FEATURE_NAMES = json.load(f)


PREPROCESSOR = joblib.load(
    ARTIFACTS_DIR / "preprocessor.joblib"
)

FINAL_RUL_MODEL = joblib.load(
    MODEL_DIR / "predictx_final_rul_model.joblib"
)

ANOMALY_MODEL = joblib.load(
    MODEL_DIR / "isolation_forest_anomaly.joblib"
)


SENSOR_COLUMNS = [
    f"sensor_{i}"
    for i in range(1, 22)
]


def create_prediction_features(
    input_df,
    rolling_window=5
):
    df = input_df.copy()

    df = df.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    for sensor in SENSOR_COLUMNS:

        df[f"{sensor}_rolling_mean"] = (
            df
            .groupby("engine_id")[sensor]
            .transform(
                lambda x: x.rolling(
                    window=rolling_window,
                    min_periods=1
                ).mean()
            )
        )

        df[f"{sensor}_rolling_std"] = (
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

        df[f"{sensor}_diff"] = (
            df
            .groupby("engine_id")[sensor]
            .diff()
        )

    return df[FEATURE_NAMES].copy()


def predict_equipment_health(
    input_df,
    rul_cap=125
):
    feature_df = create_prediction_features(
        input_df
    )

    X_processed = PREPROCESSOR.transform(
        feature_df
    )

    rul_prediction = FINAL_RUL_MODEL.predict(
        X_processed
    )

    rul_prediction = np.clip(
        rul_prediction,
        0,
        rul_cap
    )

    anomaly_labels = ANOMALY_MODEL.predict(
        X_processed
    )

    anomaly_scores = (
        -ANOMALY_MODEL.decision_function(
            X_processed
        )
    )

    result = input_df[
        ["engine_id", "cycle"]
    ].copy()

    result["Predicted_RUL"] = rul_prediction

    result["Anomaly_Flag"] = (
        anomaly_labels == -1
    ).astype(int)

    result["Anomaly_Score"] = anomaly_scores

    def classify_risk(row):

        if row["Predicted_RUL"] <= 20:
            return "Critical"

        if (
            row["Predicted_RUL"] <= 50
            or row["Anomaly_Flag"] == 1
        ):
            return "Warning"

        return "Healthy"

    result["Risk_Level"] = result.apply(
        classify_risk,
        axis=1
    )

    return result
