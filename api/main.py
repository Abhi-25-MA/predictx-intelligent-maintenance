from datetime import datetime, timezone
from time import perf_counter

from fastapi import FastAPI, HTTPException

from api.schemas import (
    PredictionRequest,
    PredictionResponse
)

from src.models.predict import predict_equipment_health


app = FastAPI(
    title="PredictX - Intelligent Predictive Maintenance API",
    description=(
        "Production-style FastAPI backend for PredictX. "
        "Provides Remaining Useful Life prediction, "
        "anomaly detection, and equipment risk assessment."
    ),
    version="1.1.0"
)


# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():

    return {
        "project": "PredictX",
        "description": "Intelligent Predictive Maintenance API",
        "version": "1.1.0",
        "status": "running"
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "service": "predictx-api"
    }


# ============================================================
# MODEL INFORMATION
# ============================================================

@app.get("/model-info")
def model_info():

    return {
        "project": "PredictX",
        "model_type": "Random Forest",
        "task": "Remaining Useful Life Prediction",
        "anomaly_detection": "Isolation Forest",
        "dataset": "NASA C-MAPSS FD001",
        "feature_count": 88,
        "rul_cap": 125,
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat()
    }


# ============================================================
# PREDICTION
# ============================================================

@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(request: PredictionRequest):

    # --------------------------------------------------------
    # Validate request size
    # --------------------------------------------------------

    if not request.records:

        raise HTTPException(
            status_code=400,
            detail="At least one sensor record is required."
        )

    if len(request.records) > 500:

        raise HTTPException(
            status_code=400,
            detail=(
                "A maximum of 500 sensor records "
                "can be submitted per request."
            )
        )

    # --------------------------------------------------------
    # Run prediction
    # --------------------------------------------------------

    start_time = perf_counter()

    try:

        records = [
            record.model_dump()
            for record in request.records
        ]

        import pandas as pd

        input_df = pd.DataFrame(records)

        predictions = predict_equipment_health(
            input_df
        )

        elapsed_time = (
            perf_counter() - start_time
        )

        result = predictions.to_dict(
            orient="records"
        )

        return {
            "predictions": result
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=(
                "Prediction failed. "
                f"Error: {str(e)}"
            )
        )