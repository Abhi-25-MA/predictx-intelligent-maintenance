from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


# ============================================================
# LOAD PROCESSED DATA
# ============================================================

X_train = np.load(
    PROCESSED_DIR / "X_train_processed.npy"
)

X_val = np.load(
    PROCESSED_DIR / "X_val_processed.npy"
)

y_train = np.load(
    PROCESSED_DIR / "y_train.npy"
)

y_val = np.load(
    PROCESSED_DIR / "y_val.npy"
)


# ============================================================
# MLFLOW CONFIGURATION
# ============================================================

MLFLOW_DB = ARTIFACTS_DIR / "mlflow.db"

tracking_uri = (
    "sqlite:///"
    + str(MLFLOW_DB.resolve()).replace("\\", "/")
)

mlflow.set_tracking_uri(
    tracking_uri
)

mlflow.set_experiment(
    "PredictX RUL Models"
)


# ============================================================
# MODEL EVALUATION FUNCTION
# ============================================================

def evaluate_model(model, X, y):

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

    return mae, rmse, r2


# ============================================================
# RANDOM FOREST
# ============================================================

with mlflow.start_run(
    run_name="Random Forest"
):

    rf_model = RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    )

    rf_model.fit(
        X_train,
        y_train
    )

    mae, rmse, r2 = evaluate_model(
        rf_model,
        X_val,
        y_val
    )

    # --------------------------------------------------------
    # Parameters
    # --------------------------------------------------------

    mlflow.log_param(
        "model",
        "RandomForestRegressor"
    )

    mlflow.log_param(
        "n_estimators",
        200
    )

    mlflow.log_param(
        "random_state",
        42
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    mlflow.log_metric(
        "MAE",
        mae
    )

    mlflow.log_metric(
        "RMSE",
        rmse
    )

    mlflow.log_metric(
        "R2",
        r2
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    mlflow.sklearn.log_model(
        rf_model,
        name="model",
        skops_trusted_types=[
            "sklearn.tree._tree.Tree"
        ]
    )

    print()
    print("Random Forest")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")


# ============================================================
# XGBOOST
# ============================================================

with mlflow.start_run(
    run_name="XGBoost"
):

    xgb_model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )

    xgb_model.fit(
        X_train,
        y_train
    )

    mae, rmse, r2 = evaluate_model(
        xgb_model,
        X_val,
        y_val
    )

    # --------------------------------------------------------
    # Parameters
    # --------------------------------------------------------

    mlflow.log_param(
        "model",
        "XGBRegressor"
    )

    mlflow.log_param(
        "n_estimators",
        300
    )

    mlflow.log_param(
        "learning_rate",
        0.05
    )

    mlflow.log_param(
        "max_depth",
        6
    )

    mlflow.log_param(
        "random_state",
        42
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    mlflow.log_metric(
        "MAE",
        mae
    )

    mlflow.log_metric(
        "RMSE",
        rmse
    )

    mlflow.log_metric(
        "R2",
        r2
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    mlflow.sklearn.log_model(
        xgb_model,
        name="model",
        skops_trusted_types=[
            "sklearn.tree._tree.Tree",
            "xgboost.core.Booster",
            "xgboost.sklearn.XGBRegressor"
        ]
    )

    print()
    print("XGBoost")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")


# ============================================================
# COMPLETION
# ============================================================

print()
print("MLflow experiment tracking completed.")