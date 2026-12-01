"""Test NVIDIA's hosted Kumo Tabular API (no GPU or local model needed).

Setup (once):
    1. Copy .env.example to .env and paste your key:  NVIDIA_API_KEY=nvapi-...
    2. Run from the project root:
           uv run python scripts/kumo_api_test.py            # tiny built-in PaySim-style sample
           uv run python scripts/kumo_api_test.py --csv      # real rows from data/raw/paysim.csv

Uses only the Python standard library, so it needs no extra packages.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URL = "https://ai.api.nvidia.com/v1/structured-data/nvidia/kumo-tabular/predictions"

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
DTYPES = {"step": "int64", "type": "string"}  # everything else is float64
STYPES = {"type": "categorical"}  # everything else is numerical

# Small hand-made PaySim-style rows: frauds empty the sender's account (TRANSFER / CASH_OUT).
SAMPLE_CONTEXT = [
    [1, "PAYMENT", 9839.64, 170136.0, 160296.36, 0.0, 0.0, "0"],
    [1, "PAYMENT", 1864.28, 21249.0, 19384.72, 0.0, 0.0, "0"],
    [1, "TRANSFER", 181.0, 181.0, 0.0, 0.0, 0.0, "1"],
    [1, "CASH_OUT", 181.0, 181.0, 0.0, 21182.0, 0.0, "1"],
    [2, "CASH_OUT", 229133.94, 15325.0, 0.0, 5083.0, 51513.44, "0"],
    [3, "TRANSFER", 215310.3, 705.0, 0.0, 22425.0, 0.0, "0"],
    [5, "TRANSFER", 2806.0, 2806.0, 0.0, 0.0, 0.0, "1"],
    [5, "CASH_OUT", 2806.0, 2806.0, 0.0, 26202.0, 0.0, "1"],
    [7, "DEBIT", 5337.77, 41720.0, 36382.23, 41898.0, 40348.79, "0"],
    [9, "CASH_IN", 143236.26, 0.0, 0.0, 608932.17, 97263.78, "0"],
    [10, "TRANSFER", 20128.0, 20128.0, 0.0, 0.0, 0.0, "1"],
    [12, "PAYMENT", 7107.77, 183195.0, 176087.23, 0.0, 0.0, "0"],
]
SAMPLE_QUERY = [
    [13, "TRANSFER", 95000.0, 95000.0, 0.0, 0.0, 0.0],  # looks like fraud
    [13, "PAYMENT", 3400.5, 52000.0, 48599.5, 0.0, 0.0],  # looks normal
]


def load_api_key() -> str:
    """Read NVIDIA_API_KEY from the environment or from the project's .env file."""
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() and not key.strip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    key = os.environ.get("NVIDIA_API_KEY", "")
    if not key.startswith("nvapi-"):
        raise SystemExit("NVIDIA_API_KEY not found. Copy .env.example to .env and paste your key.")
    return key


def rows_from_csv(n_context: int, n_query: int, seed: int = 0) -> tuple[list, list, list]:
    """Sample real PaySim rows: all-fraud-balanced context + a few query rows with known labels."""
    import pandas as pd

    path = ROOT / "data" / "raw" / "paysim.csv"
    if not path.exists():
        raise SystemExit(
            f"{path} not found. Download it with: "
            "uv run python -m fraud_detection.data --dataset paysim"
        )
    df = pd.read_csv(path, usecols=[*FEATURES, TARGET])  # all 6.3M rows, ~10 s
    frauds, normals = df[df[TARGET] == 1], df[df[TARGET] == 0]
    half = min(n_context // 2, len(df[df[TARGET] == 1]) - n_query)  # leave frauds for queries
    ctx = pd.concat(
        [
            frauds.sample(min(half, len(frauds)), random_state=seed),
            normals.sample(n_context - min(half, len(frauds)), random_state=seed),
        ]
    )
    rest = df.drop(ctx.index)
    qry = pd.concat(
        [
            rest[rest[TARGET] == 1].sample(n_query // 2, random_state=seed + 1),
            rest[rest[TARGET] == 0].sample(n_query - n_query // 2, random_state=seed + 1),
        ]
    )
    ctx = ctx.sample(frac=1, random_state=seed)

    def to_rows(frame, with_target):
        cols = [*FEATURES, TARGET] if with_target else FEATURES
        out = frame[cols].astype(object).values.tolist()
        for r in out:
            r[0], r[1] = int(r[0]), str(r[1])
            if with_target:
                r[-1] = str(int(r[-1]))
        return out

    return to_rows(ctx, True), to_rows(qry, False), [str(int(v)) for v in qry[TARGET]]


def build_payload(context_rows: list, query_rows: list) -> dict:
    columns = {"row_id": {"dtype": "string", "stype": "ID", "nullable": False}}
    for c in FEATURES:
        columns[c] = {"dtype": DTYPES.get(c, "float64"), "stype": STYPES.get(c, "numerical")}
    columns[TARGET] = {"dtype": "string", "stype": "categorical"}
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
            "instance_table": {"columns": columns, "primary_key": "row_id"},
            "related_tables": {},
            "relationships": [],
        },
        "context": {
            "instance_table": {
                "format": "arrays",
                "columns": ["row_id", *FEATURES, TARGET],
                "rows": [[f"ctx-{i}", *r] for i, r in enumerate(context_rows)],
            },
            "related_tables": {},
        },
        "predict": {
            "instance_table": {
                "format": "arrays",
                "columns": ["row_id", *FEATURES],
                "rows": [[f"q-{i}", *r] for i, r in enumerate(query_rows)],
            },
            "related_tables": {},
        },
        "output": {"fields": ["prediction", "probabilities"]},
    }


def call_api(payload: dict, api_key: str, url: str) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:2000]
        hint = {
            401: "key is wrong or not active yet",
            403: "key has no access to this model",
            404: "URL is wrong: check the Build tab on build.nvidia.com",
            422: "request format problem (see body)",
            429: "rate limit: wait and retry",
        }
        raise SystemExit(f"HTTP {e.code} ({hint.get(e.code, 'see body')}):\n{body}") from None


def main() -> None:
    parser = argparse.ArgumentParser(description="Test the hosted Kumo Tabular API")
    parser.add_argument("--csv", action="store_true", help="use real rows from data/raw/paysim.csv")
    parser.add_argument("--context", type=int, default=500, help="context rows with --csv")
    parser.add_argument("--queries", type=int, default=10, help="query rows with --csv")
    args = parser.parse_args()

    api_key = load_api_key()
    url = os.environ.get("KUMO_API_URL", DEFAULT_URL)

    if args.csv:
        ctx, qry, truth = rows_from_csv(args.context, args.queries)
    else:
        ctx, qry, truth = SAMPLE_CONTEXT, SAMPLE_QUERY, ["1 (expected)", "0 (expected)"]

    print(f"POST {url}\n{len(ctx)} context rows, {len(qry)} query rows ...")
    result = call_api(build_payload(ctx, qry), api_key, url)
    print(json.dumps(result, indent=2)[:4000])
    print("\nTrue labels of the query rows, in order:", truth)


if __name__ == "__main__":
    main()
