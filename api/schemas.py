from datetime import datetime
from typing import List

from pydantic import BaseModel, Field


class SensorRecord(BaseModel):
    engine_id: int = Field(..., description="Engine identifier")
    cycle: int = Field(..., description="Operating cycle")

    setting_1: float
    setting_2: float
    setting_3: float

    sensor_1: float
    sensor_2: float
    sensor_3: float
    sensor_4: float
    sensor_5: float
    sensor_6: float
    sensor_7: float
    sensor_8: float
    sensor_9: float
    sensor_10: float
    sensor_11: float
    sensor_12: float
    sensor_13: float
    sensor_14: float
    sensor_15: float
    sensor_16: float
    sensor_17: float
    sensor_18: float
    sensor_19: float
    sensor_20: float
    sensor_21: float


class PredictionRequest(BaseModel):
    records: List[SensorRecord]


class PredictionResult(BaseModel):
    engine_id: int
    cycle: int
    Predicted_RUL: float
    Anomaly_Flag: int
    Anomaly_Score: float
    Risk_Level: str


class PredictionResponse(BaseModel):
    predictions: List[PredictionResult]


class PredictionHistoryItem(BaseModel):
    id: int
    engine_id: int
    cycle: int
    predicted_rul: float
    anomaly_flag: int
    anomaly_score: float
    risk_level: str
    created_at: datetime


class PredictionHistoryResponse(BaseModel):
    predictions: List[PredictionHistoryItem]