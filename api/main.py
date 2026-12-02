from contextlib import asynccontextmanager
from datetime import datetime, timezone
from time import perf_counter

from fastapi import Depends, FastAPI, HTTPException, Query
from sqlalchemy.orm import Session

from api.schemas import (
    PredictionHistoryItem,
    PredictionHistoryResponse,
    PredictionRequest,
    PredictionResponse,
)

from database.connection import Base, engine, get_db
from database.models import PredictionLog

from src.models.predict import predict_equipment_health


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize the database tables when the FastAPI
    application starts.
    """
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(
    lifespan=lifespan,
    title="PredictX - Intelligent Predictive Maintenance API",
    description=(
        "Production-style FastAPI backend for PredictX. "
        "Provides Remaining Useful Life prediction, "
        "anomaly detection, equipment risk assessment, "
        "and persistent prediction history."
    ),
    version="1.2.0",
)


@app.get("/")
def root():
    return {
        "project": "PredictX",
        "description": "Intelligent Predictive Maintenance API",
        "version": "1.2.0",
        "status": "running",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "predictx-api",
    }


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
        ).isoformat(),
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(
    request: PredictionRequest,
    db: Session = Depends(get_db),
):
    """
    Generate RUL and anomaly predictions and
    persist the results in PostgreSQL.
    """

    if not request.records:
        raise HTTPException(
            status_code=400,
            detail="At least one sensor record is required.",
        )

    if len(request.records) > 500:
        raise HTTPException(
            status_code=400,
            detail=(
                "A maximum of 500 sensor records "
                "can be submitted per request."
            ),
        )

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

        result = predictions.to_dict(
            orient="records"
        )

        # Save predictions to PostgreSQL.
        for prediction in result:
            prediction_log = PredictionLog(
                engine_id=int(
                    prediction["engine_id"]
                ),
                cycle=int(
                    prediction["cycle"]
                ),
                predicted_rul=float(
                    prediction["Predicted_RUL"]
                ),
                anomaly_flag=int(
                    prediction["Anomaly_Flag"]
                ),
                anomaly_score=float(
                    prediction["Anomaly_Score"]
                ),
                risk_level=str(
                    prediction["Risk_Level"]
                ),
            )

            db.add(prediction_log)

        db.commit()

        elapsed_time = perf_counter() - start_time

        return {
            "predictions": result
        }

    except Exception as e:
        db.rollback()

        raise HTTPException(
            status_code=500,
            detail=(
                "Prediction failed. "
                f"Error: {str(e)}"
            ),
        )


@app.get(
    "/predictions",
    response_model=PredictionHistoryResponse,
)
def get_prediction_history(
    engine_id: int | None = Query(
        default=None,
        description="Optional engine identifier",
    ),
    limit: int = Query(
        default=50,
        ge=1,
        le=500,
        description="Maximum number of records to return",
    ),
    db: Session = Depends(get_db),
):
    """
    Retrieve prediction history stored in PostgreSQL.

    Optionally filter by engine_id.
    """

    query = (
        db.query(PredictionLog)
        .order_by(
            PredictionLog.created_at.desc()
        )
    )

    if engine_id is not None:
        query = query.filter(
            PredictionLog.engine_id == engine_id
        )

    records = query.limit(limit).all()

    return {
        "predictions": [
            PredictionHistoryItem(
                id=record.id,
                engine_id=record.engine_id,
                cycle=record.cycle,
                predicted_rul=record.predicted_rul,
                anomaly_flag=record.anomaly_flag,
                anomaly_score=record.anomaly_score,
                risk_level=record.risk_level,
                created_at=record.created_at,
            )
            for record in records
        ]
    }