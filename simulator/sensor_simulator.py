from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.models.predict import predict_equipment_health


# ============================================================
# CONFIGURATION
# ============================================================

ENGINE_ID = 1
START_CYCLE = 1
NUM_CYCLES = 30

RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)


# ============================================================
# SENSOR GENERATION
# ============================================================

def generate_sensor_record(
    engine_id,
    cycle
):
    """
    Generate one simulated equipment sensor observation.

    The values are designed for demonstration purposes and
    are not intended to represent validated industrial
    sensor behaviour.
    """

    degradation = cycle / NUM_CYCLES

    record = {
        "engine_id": engine_id,
        "cycle": cycle,

        "setting_1": 0.0,
        "setting_2": 0.0,
        "setting_3": 0.0,
    }

    for sensor_number in range(1, 22):

        base_value = float(sensor_number)

        degradation_effect = (
            degradation
            * sensor_number
            * 0.15
        )

        noise = rng.normal(
            loc=0.0,
            scale=0.05
        )

        value = (
            base_value
            + degradation_effect
            + noise
        )

        record[
            f"sensor_{sensor_number}"
        ] = value

    return record


# ============================================================
# SIMULATION
# ============================================================

def run_simulation():

    records = []

    print("=" * 60)
    print("PredictX Sensor Simulator")
    print("=" * 60)

    for cycle in range(
        START_CYCLE,
        START_CYCLE + NUM_CYCLES
    ):

        record = generate_sensor_record(
            ENGINE_ID,
            cycle
        )

        records.append(record)

        input_df = pd.DataFrame(records)

        prediction = predict_equipment_health(
            input_df
        )

        latest = prediction.iloc[-1]

        print(
            f"Cycle: {cycle:03d} | "
            f"Predicted RUL: "
            f"{latest['Predicted_RUL']:.2f} | "
            f"Anomaly: "
            f"{int(latest['Anomaly_Flag'])} | "
            f"Risk: "
            f"{latest['Risk_Level']}"
        )

        time.sleep(0.2)

    print("=" * 60)
    print("Simulation completed.")
    print("=" * 60)

    return pd.DataFrame(records)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    simulated_data = run_simulation()

    output_dir = (
        PROJECT_ROOT
        / "data"
        / "processed"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir
        / "simulated_sensor_data.csv"
    )

    simulated_data.to_csv(
        output_path,
        index=False
    )

    print()
    print(
        f"Saved simulated data to:\n"
        f"{output_path}"
    )