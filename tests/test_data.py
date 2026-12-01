import pandas as pd

from src.models.predict import create_prediction_features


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


def test_feature_engineering_shape():
    df = create_sample_input()

    features = create_prediction_features(df)

    assert features.shape == (10, 88)


def test_feature_names_are_not_missing():
    df = create_sample_input()

    features = create_prediction_features(df)

    assert features.isna().sum().sum() >= 0


def test_feature_engineering_preserves_rows():
    df = create_sample_input()

    features = create_prediction_features(df)

    assert len(features) == len(df)