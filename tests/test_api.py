from fastapi.testclient import TestClient

from api.main import app


client = TestClient(app)


def create_sample_record():

    record = {
        "engine_id": 1,
        "cycle": 1,
        "setting_1": 0.0,
        "setting_2": 0.0,
        "setting_3": 0.0,
    }

    for i in range(1, 22):
        record[f"sensor_{i}"] = float(i + 1)

    return record


def test_root_endpoint():

    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["project"] == "PredictX"


def test_health_endpoint():

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["status"] == "healthy"


def test_prediction_endpoint():

    record = create_sample_record()

    response = client.post(
        "/predict",
        json={
            "records": [record]
        }
    )

    assert response.status_code == 200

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

    prediction = response.json()["predictions"][0]

    expected_fields = [
        "engine_id",
        "cycle",
        "Predicted_RUL",
        "Anomaly_Flag",
        "Anomaly_Score",
        "Risk_Level",
    ]

    for field in expected_fields:
        assert field in prediction

def test_model_info_endpoint():

    response = client.get(
        "/model-info"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["project"] == "PredictX"
    assert data["model_type"] == "Random Forest"
    assert data["anomaly_detection"] == "Isolation Forest"
    assert data["feature_count"] == 88
    assert data["rul_cap"] == 125


def test_empty_prediction_request():

    response = client.post(
        "/predict",
        json={
            "records": []
        }
    )

    assert response.status_code == 400


def test_prediction_request_limit():

    record = create_sample_record()

    records = [
        record
        for _ in range(501)
    ]

    response = client.post(
        "/predict",
        json={
            "records": records
        }
    )

    assert response.status_code == 400