import pandas as pd

from src.models.predict import predict_equipment_health


def create_sample_input():
    rows = []

    for cycle in range(1, 11):

        row = {
            "engine_id": 1,
            "cycle": cycle,
            "setting_1": 0.0,
            "setting_2": 0.0,
            "setting_3": 0.0,
        }

        for i in range(1, 22):
            row[f"sensor_{i}"] = float(i + cycle)

        rows.append(row)

    return pd.DataFrame(rows)


def test_prediction_output_columns():

    df = create_sample_input()

    result = predict_equipment_health(df)

    expected_columns = [
        "engine_id",
        "cycle",
        "Predicted_RUL",
        "Anomaly_Flag",
        "Anomaly_Score",
        "Risk_Level",
    ]

    assert list(result.columns) == expected_columns


def test_prediction_row_count():

    df = create_sample_input()

    result = predict_equipment_health(df)

    assert len(result) == len(df)


def test_rul_is_non_negative():

    df = create_sample_input()

    result = predict_equipment_health(df)

    assert (result["Predicted_RUL"] >= 0).all()


def test_anomaly_flag_values():

    df = create_sample_input()

    result = predict_equipment_health(df)

    assert set(result["Anomaly_Flag"].unique()).issubset({0, 1})


def test_risk_levels_are_valid():

    df = create_sample_input()

    result = predict_equipment_health(df)

    valid_levels = {
        "Healthy",
        "Warning",
        "Critical",
    }

    assert set(result["Risk_Level"].unique()).issubset(
        valid_levels
    )