from fastapi import FastAPI, HTTPException

from api.schemas import (
    PredictionRequest,
    PredictionResponse
)

from src.models.predict import predict_equipment_health


app = FastAPI(
    title="PredictX - Intelligent Predictive Maintenance API",
    description=(
        "FastAPI backend for PredictX predictive maintenance. "
        "Provides RUL prediction, anomaly detection, and equipment risk level."
    ),
    version="1.0.0"
)


@app.get("/")
def root():
    return {
        "project": "PredictX",
        "description": "Intelligent Predictive Maintenance API",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(request: PredictionRequest):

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

        return {
            "predictions": predictions.to_dict(
                orient="records"
            )
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )