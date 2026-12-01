from pathlib import Path
import json
import urllib.request
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "CMAPSSData"
    / "test_FD001.txt"
)


columns = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)


df = pd.read_csv(
    DATA_PATH,
    sep=r"\s+",
    header=None,
    names=columns
)


# Use the complete history of the first engine
sample_df = (
    df[df["engine_id"] == 1]
    .copy()
)


payload = {
    "records": sample_df.to_dict(
        orient="records"
    )
}


data = json.dumps(payload).encode("utf-8")


request = urllib.request.Request(
    "http://127.0.0.1:8000/predict",
    data=data,
    headers={
        "Content-Type": "application/json"
    },
    method="POST"
)


with urllib.request.urlopen(request) as response:
    result = json.loads(
        response.read().decode("utf-8")
    )


print(json.dumps(result, indent=2))