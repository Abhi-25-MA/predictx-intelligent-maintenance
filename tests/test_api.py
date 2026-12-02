import sys
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

# Make project root importable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from api.main import app
from database.connection import Base, get_db
from database.models import PredictionLog


# ---------------------------------------------------------
# Test database
# ---------------------------------------------------------

TEST_DATABASE_URL = "sqlite://"

test_engine = create_engine(
    TEST_DATABASE_URL,
    connect_args={
        "check_same_thread": False
    },
    poolclass=StaticPool,
)

TestingSessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=test_engine,
)


def override_get_db():
    db = TestingSessionLocal()

    try:
        yield db
    finally:
        db.close()


# Create the test database tables.
Base.metadata.create_all(
    bind=test_engine
)

# Replace the production database dependency
# with the in-memory test database.
app.dependency_overrides[get_db] = override_get_db


client = TestClient(app)


# ---------------------------------------------------------
# Sample sensor record
# ---------------------------------------------------------

def create_sample_record():
    record = {
        "engine_id": 1,
        "cycle": 10,

        "setting_1": 0.0023,
        "setting_2": 0.0001,
        "setting_3": 100.0,

        "sensor_1": 518.67,
        "sensor_2": 642.23,
        "sensor_3": 1589.70,
        "sensor_4": 1400.60,
        "sensor_5": 14.62,
        "sensor_6": 21.61,
        "sensor_7": 554.36,
        "sensor_8": 2388.06,
        "sensor_9": 9046.19,
        "sensor_10": 1.30,
        "sensor_11": 47.47,
        "sensor_12": 521.66,
        "sensor_13": 2388.02,
        "sensor_14": 8138.62,
        "sensor_15": 8.4195,
        "sensor_16": 0.03,
        "sensor_17": 392,
        "sensor_18": 2388,
        "sensor_19": 100.0,
        "sensor_20": 39.06,
        "sensor_21": 23.4190,
    }

    return record


# ---------------------------------------------------------
# Basic API tests
# ---------------------------------------------------------

def test_root_endpoint():

    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["project"] == "PredictX"
    assert data["status"] == "running"


def test_health_endpoint():

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"


def test_model_info_endpoint():

    response = client.get("/model-info")

    assert response.status_code == 200

    data = response.json()

    assert data["project"] == "PredictX"
    assert data["model_type"] == "Random Forest"
    assert data["anomaly_detection"] == "Isolation Forest"
    assert data["feature_count"] == 88
    assert data["rul_cap"] == 125


# ---------------------------------------------------------
# Prediction endpoint
# ---------------------------------------------------------

def test_prediction_endpoint():

    record = create_sample_record()

    response = client.post(
        "/predict",
        json={
            "records": [record]
        }
    )

    # Helpful debugging if the API returns an error.
    assert response.status_code == 200, response.text

    data = response.json()

    assert "predictions" in data
    assert len(data["predictions"]) == 1


def test_prediction_response_fields():

    record = create_sample_record()

    response = client.post(
        "/predict",
        json={
            "records": [record]
        }
    )

    assert response.status_code == 200, response.text

    prediction = response.json()["predictions"][0]

    assert "engine_id" in prediction
    assert "cycle" in prediction
    assert "Predicted_RUL" in prediction
    assert "Anomaly_Flag" in prediction
    assert "Anomaly_Score" in prediction
    assert "Risk_Level" in prediction

    assert prediction["engine_id"] == 1
    assert prediction["cycle"] == 10


def test_empty_prediction_request():

    response = client.post(
        "/predict",
        json={
            "records": []
        }
    )

    assert response.status_code == 400


def test_prediction_record_limit():

    record = create_sample_record()

    records = [record] * 501

    response = client.post(
        "/predict",
        json={
            "records": records
        }
    )

    assert response.status_code == 400


# ---------------------------------------------------------
# Prediction history
# ---------------------------------------------------------

def test_prediction_history():

    # First create a prediction so there is
    # something in the test database.
    record = create_sample_record()

    prediction_response = client.post(
        "/predict",
        json={
            "records": [record]
        }
    )

    assert prediction_response.status_code == 200

    response = client.get(
        "/predictions"
    )

    assert response.status_code == 200

    data = response.json()

    assert "predictions" in data
    assert len(data["predictions"]) >= 1


def test_prediction_history_engine_filter():

    # Create a prediction for engine 1.
    record = create_sample_record()

    prediction_response = client.post(
        "/predict",
        json={
            "records": [record]
        }
    )

    assert prediction_response.status_code == 200

    response = client.get(
        "/predictions?engine_id=1"
    )

    assert response.status_code == 200

    data = response.json()

    assert "predictions" in data

    for prediction in data["predictions"]:
        assert prediction["engine_id"] == 1


def test_prediction_history_limit():

    response = client.get(
        "/predictions?limit=10"
    )

    assert response.status_code == 200

    data = response.json()

    assert "predictions" in data

    assert len(data["predictions"]) <= 10


# ---------------------------------------------------------
# Database verification
# ---------------------------------------------------------

def test_prediction_saved_to_database():

    record = create_sample_record()

    response = client.post(
        "/predict",
        json={
            "records": [record]
        }
    )

    assert response.status_code == 200

    db = TestingSessionLocal()

    try:
        saved_prediction = (
            db.query(PredictionLog)
            .filter(
                PredictionLog.engine_id == 1
            )
            .order_by(
                PredictionLog.id.desc()
            )
            .first()
        )

        assert saved_prediction is not None
        assert saved_prediction.engine_id == 1
        assert saved_prediction.cycle == 10

    finally:
        db.close()