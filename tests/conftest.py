import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# TEST DOUBLES
# ============================================================

class DummyPreprocessor:

    def transform(self, X):

        return X.fillna(0).to_numpy()


class DummyRULModel:

    def predict(self, X):

        return np.full(
            len(X),
            100.0
        )


class DummyAnomalyModel:

    def predict(self, X):

        return np.ones(
            len(X)
        )

    def decision_function(self, X):

        return np.full(
            len(X),
            -0.1
        )


# ============================================================
# PYTEST FIXTURE
# ============================================================

def pytest_configure():

    import src.models.predict as predict_module

    predict_module.PREPROCESSOR = (
        DummyPreprocessor()
    )

    predict_module.FINAL_RUL_MODEL = (
        DummyRULModel()
    )

    predict_module.ANOMALY_MODEL = (
        DummyAnomalyModel()
    )