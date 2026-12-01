from pathlib import Path

import json
import numpy as np
import pandas as pd

from scipy.stats import ks_2samp
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

MONITORING_DIR = ARTIFACTS_DIR / "monitoring"

MONITORING_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD VALIDATION DATA
# ============================================================

X_train = np.load(
    PROCESSED_DIR / "X_train_processed.npy"
)

X_val = np.load(
    PROCESSED_DIR / "X_val_processed.npy"
)

y_val = np.load(
    PROCESSED_DIR / "y_val.npy"
)


# ============================================================
# LOAD FEATURE NAMES
# ============================================================

with open(
    ARTIFACTS_DIR / "feature_names.json",
    "r"
) as f:

    feature_names = json.load(f)


# ============================================================
# LOAD PREDICTIONS
# ============================================================

final_model_comparison = pd.read_csv(
    ARTIFACTS_DIR / "final_model_comparison.csv"
)

best_model_name = (
    final_model_comparison
    .sort_values("MAE")
    .iloc[0]["Model"]
)


# ============================================================
# LOAD FINAL MODEL
# ============================================================

import joblib

final_model = joblib.load(
    ARTIFACTS_DIR
    / "models"
    / "predictx_final_rul_model.joblib"
)

anomaly_model = joblib.load(
    ARTIFACTS_DIR
    / "models"
    / "isolation_forest_anomaly.joblib"
)


# ============================================================
# 1. DATA DRIFT DETECTION
# ============================================================

def calculate_data_drift(
    reference_data,
    current_data,
    feature_names,
    significance_level=0.05
):

    drift_results = []

    for index, feature in enumerate(feature_names):

        reference_feature = reference_data[:, index]
        current_feature = current_data[:, index]

        statistic, p_value = ks_2samp(
            reference_feature,
            current_feature
        )

        drift_detected = (
            p_value < significance_level
        )

        drift_results.append({
            "Feature": feature,
            "KS_Statistic": statistic,
            "P_Value": p_value,
            "Drift_Detected": drift_detected
        })

    return pd.DataFrame(
        drift_results
    )


# ============================================================
# 2. MODEL PERFORMANCE MONITORING
# ============================================================

def calculate_model_performance(
    model,
    X,
    y
):

    predictions = model.predict(X)

    mae = mean_absolute_error(
        y,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y,
            predictions
        )
    )

    r2 = r2_score(
        y,
        predictions
    )

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2)
    }, predictions


# ============================================================
# 3. PREDICTION DRIFT
# ============================================================

def calculate_prediction_statistics(
    predictions
):

    return {
        "mean": float(
            np.mean(predictions)
        ),
        "median": float(
            np.median(predictions)
        ),
        "std": float(
            np.std(predictions)
        ),
        "minimum": float(
            np.min(predictions)
        ),
        "maximum": float(
            np.max(predictions)
        )
    }


# ============================================================
# 4. ANOMALY MONITORING
# ============================================================

def calculate_anomaly_statistics(
    model,
    X
):

    labels = model.predict(X)

    anomaly_flags = (
        labels == -1
    ).astype(int)

    anomaly_count = int(
        anomaly_flags.sum()
    )

    total_count = len(
        anomaly_flags
    )

    anomaly_rate = (
        anomaly_count / total_count
    )

    return {
        "total_observations": total_count,
        "anomaly_count": anomaly_count,
        "anomaly_rate": float(
            anomaly_rate
        )
    }


# ============================================================
# RUN DATA DRIFT MONITORING
# ============================================================

print()
print("=" * 60)
print("PredictX Monitoring")
print("=" * 60)

print()
print("Best model:")
print(best_model_name)


drift_results = calculate_data_drift(
    reference_data=X_train,
    current_data=X_val,
    feature_names=feature_names
)


# ============================================================
# SAVE DRIFT RESULTS
# ============================================================

drift_path = (
    MONITORING_DIR
    / "data_drift_results.csv"
)

drift_results.to_csv(
    drift_path,
    index=False
)


# ============================================================
# DRIFT SUMMARY
# ============================================================

drifted_features = int(
    drift_results["Drift_Detected"].sum()
)

total_features = len(
    drift_results
)

drift_percentage = (
    drifted_features
    / total_features
    * 100
)


print()
print("Data Drift")
print("-" * 60)
print(
    f"Drifted features: "
    f"{drifted_features}/{total_features}"
)

print(
    f"Drift percentage: "
    f"{drift_percentage:.2f}%"
)


# ============================================================
# MODEL PERFORMANCE
# ============================================================

performance, predictions = (
    calculate_model_performance(
        final_model,
        X_val,
        y_val
    )
)


print()
print("Model Performance")
print("-" * 60)
print(
    f"MAE:  {performance['MAE']:.4f}"
)

print(
    f"RMSE: {performance['RMSE']:.4f}"
)

print(
    f"R2:   {performance['R2']:.4f}"
)


# ============================================================
# PREDICTION STATISTICS
# ============================================================

prediction_statistics = (
    calculate_prediction_statistics(
        predictions
    )
)


print()
print("Prediction Statistics")
print("-" * 60)

print(
    f"Mean:   "
    f"{prediction_statistics['mean']:.4f}"
)

print(
    f"Median: "
    f"{prediction_statistics['median']:.4f}"
)

print(
    f"Std:    "
    f"{prediction_statistics['std']:.4f}"
)

print(
    f"Minimum:"
    f" {prediction_statistics['minimum']:.4f}"
)

print(
    f"Maximum:"
    f" {prediction_statistics['maximum']:.4f}"
)


# ============================================================
# ANOMALY MONITORING
# ============================================================

anomaly_statistics = (
    calculate_anomaly_statistics(
        anomaly_model,
        X_val
    )
)


print()
print("Anomaly Monitoring")
print("-" * 60)

print(
    f"Total observations: "
    f"{anomaly_statistics['total_observations']}"
)

print(
    f"Anomalies detected: "
    f"{anomaly_statistics['anomaly_count']}"
)

print(
    f"Anomaly rate: "
    f"{anomaly_statistics['anomaly_rate'] * 100:.2f}%"
)


# ============================================================
# OVERALL MONITORING REPORT
# ============================================================

monitoring_report = {

    "best_model": best_model_name,

    "data_drift": {
        "drifted_features": drifted_features,
        "total_features": total_features,
        "drift_percentage": float(
            drift_percentage
        )
    },

    "model_performance": performance,

    "prediction_statistics": (
        prediction_statistics
    ),

    "anomaly_monitoring": (
        anomaly_statistics
    )
}


# ============================================================
# SAVE MONITORING REPORT
# ============================================================

report_path = (
    MONITORING_DIR
    / "monitoring_report.json"
)

with open(
    report_path,
    "w"
) as f:

    json.dump(
        monitoring_report,
        f,
        indent=4
    )


# ============================================================
# COMPLETION
# ============================================================

print()
print("=" * 60)
print("Monitoring completed successfully.")
print("=" * 60)

print()
print(
    f"Drift report: {drift_path}"
)

print(
    f"Monitoring report: {report_path}"
)