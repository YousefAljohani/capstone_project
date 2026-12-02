import json
import os
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

API_URL = os.getenv(
    "KUMO_API_URL",
    "https://ai.api.nvidia.com/v1/structured-data/nvidia/kumo-tabular/predictions",
)

CSV_PATH = ROOT / "data" / "raw" / "paysim.csv"

FEATURES = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]

TARGET = "isFraud"

CONTEXT_SIZE = 5000
FRAUD_ROWS = 500
NORMAL_ROWS = 4500

THRESHOLD = 0.892


def load_api_key():
    """Read NVIDIA API key from environment or .env file."""

    api_key = os.getenv("NVIDIA_API_KEY")

    if not api_key:
        env_path = ROOT / ".env"

        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("NVIDIA_API_KEY="):
                    api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break

    if not api_key or not api_key.startswith("nvapi-"):
        raise RuntimeError("NVIDIA_API_KEY is missing or invalid. Check your .env file.")

    return api_key


def load_context(seed=42):
    """Load a balanced 5000-row context with low memory usage."""

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"PaySim dataset not found: {CSV_PATH}")

    columns = FEATURES + [TARGET]
    rng = np.random.default_rng(seed)

    limits = {
        0: NORMAL_ROWS,
        1: FRAUD_ROWS,
    }

    samples = {
        0: pd.DataFrame(),
        1: pd.DataFrame(),
    }

    seen = {0: 0, 1: 0}

    dtypes = {
        "step": "int16",
        "type": "object",
        "amount": "float32",
        "oldbalanceOrg": "float32",
        "newbalanceOrig": "float32",
        "oldbalanceDest": "float32",
        "newbalanceDest": "float32",
        TARGET: "int8",
    }

    for chunk in pd.read_csv(
        CSV_PATH,
        usecols=columns,
        dtype=dtypes,
        chunksize=10_000,
    ):
        for label, limit in limits.items():
            new_rows = chunk.loc[chunk[TARGET] == label]
            new_count = len(new_rows)

            if new_count == 0:
                continue

            old_count = seen[label]
            desired = min(limit, old_count + new_count)

            keep_old = rng.hypergeometric(
                old_count,
                new_count,
                desired,
            )

            keep_new = desired - keep_old

            old_sample = samples[label]

            if keep_old:
                old_sample = old_sample.sample(
                    n=keep_old,
                    random_state=int(rng.integers(0, 2**32)),
                )
            else:
                old_sample = old_sample.iloc[:0]

            if keep_new:
                new_rows = new_rows.sample(
                    n=keep_new,
                    random_state=int(rng.integers(0, 2**32)),
                )
            else:
                new_rows = new_rows.iloc[:0]

            samples[label] = pd.concat(
                [old_sample, new_rows],
                ignore_index=True,
            )

            seen[label] += new_count

        del chunk

    if len(samples[0]) != NORMAL_ROWS or len(samples[1]) != FRAUD_ROWS:
        raise ValueError("Could not collect the required context rows.")

    context = pd.concat(
        [samples[0], samples[1]],
        ignore_index=True,
    )

    return context.sample(
        frac=1,
        random_state=seed,
    ).reset_index(drop=True)


def build_payload(context: pd.DataFrame, transaction: dict) -> dict:
    columns = {
        "row_id": {
            "dtype": "string",
            "stype": "ID",
            "nullable": False,
        }
    }

    for column in FEATURES:
        columns[column] = {
            "dtype": DTYPES.get(column, "float64"),
            "stype": STYPES.get(column, "numerical"),
        }

    columns[TARGET] = {
        "dtype": "string",
        "stype": "categorical",
    }

    context_rows = []

    for i, row in enumerate(context[FEATURES + [TARGET]].itertuples(index=False, name=None)):
        values = [
            int(row[0]),
            str(row[1]),
            *[float(value) for value in row[2:7]],
            str(int(row[7])),
        ]
        context_rows.append([f"ctx-{i}", *values])

    query_values = [
        int(transaction["step"]),
        str(transaction["type"]),
        *[float(transaction[column]) for column in FEATURES[2:]],
    ]

    return {
        "model": "kumo-tabular",
        "task": {
            "kind": "classification",
            "target": {
                "column_name": TARGET,
                "dtype": "string",
                "classes": ["0", "1"],
                "positive_class": "1",
            },
        },
        "schema": {
            "instance_table": {
                "columns": columns,
                "primary_key": "row_id",
            },
            "related_tables": {},
            "relationships": [],
        },
        "context": {
            "instance_table": {
                "format": "arrays",
                "columns": ["row_id", *FEATURES, TARGET],
                "rows": context_rows,
            },
            "related_tables": {},
        },
        "predict": {
            "instance_table": {
                "format": "arrays",
                "columns": ["row_id", *FEATURES],
                "rows": [["q-0", *query_values]],
            },
            "related_tables": {},
        },
        "output": {
            "fields": ["prediction", "probabilities"],
        },
    }


def call_kumo_api(payload):
    """Send transaction to NVIDIA Kumo API."""

    api_key = load_api_key()

    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))

    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"NVIDIA API returned HTTP {error.code}: {details}") from error

    except urllib.error.URLError as error:
        raise RuntimeError(f"Could not connect to NVIDIA API: {error.reason}") from error


def predict_transaction(transaction, context):
    """Return fraud probability and alert decision."""

    payload = build_payload(context, transaction)
    result = call_kumo_api(payload)

    predictions = result.get("predictions", [])

    if not predictions:
        raise RuntimeError("NVIDIA API returned no predictions.")

    probabilities = predictions[0].get("probabilities", {})
    fraud_probability = probabilities.get("1")

    if fraud_probability is None:
        raise RuntimeError("Fraud probability was not found in API response.")

    fraud_probability = float(fraud_probability)
    is_fraud = fraud_probability >= THRESHOLD

    return {
        "fraud_probability": fraud_probability,
        "is_fraud": is_fraud,
        "alert": "ALERT" if is_fraud else "NO_ALERT",
        "threshold": THRESHOLD,
        "model": "nvidia-kumo-tabular",
    }
