"""Measure how long one prediction takes for each saved model.

    uv run python -m fraud_detection.latency --dataset creditcard
    uv run python -m fraud_detection.latency --dataset paysim

Needs the models saved by `fraud_detection.pipeline` (models/ folder). Single-row requests
mimic an API call. The numbers depend on the computer, so run it on the machine that matters.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud_detection.config import find_project_root, load_config
from fraud_detection.data import DATASETS
from fraud_detection.evaluate import save_json
from fraud_detection.features import get_spec, prepare_data
from fraud_detection.train import MODEL_NAMES


def single_row_latency_ms(model, X: pd.DataFrame, n_requests: int = 200, warmup: int = 10) -> dict:
    """Time `n_requests` one-row predict_proba calls (after a short warm-up)."""
    rows = [X.iloc[[i]] for i in range(min(n_requests + warmup, len(X)))]
    for row in rows[:warmup]:
        model.predict_proba(row)
    times = []
    for row in rows[warmup:]:
        start = time.perf_counter()
        model.predict_proba(row)
        times.append((time.perf_counter() - start) * 1000)
    return {
        "p50_ms": round(float(np.percentile(times, 50)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "requests": len(times),
    }


def batch_rows_per_second(model, X: pd.DataFrame, batch_size: int = 5000) -> float:
    """How many rows per second the model scores in one big batch."""
    batch = X.iloc[:batch_size]
    model.predict_proba(batch.iloc[:10])
    start = time.perf_counter()
    model.predict_proba(batch)
    return round(len(batch) / (time.perf_counter() - start))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prediction latency of the saved models")
    parser.add_argument("--dataset", choices=list(DATASETS), default="creditcard")
    parser.add_argument("--requests", type=int, default=200)
    args = parser.parse_args()

    cfg = load_config()
    spec = get_spec(args.dataset)
    _, loader = DATASETS[args.dataset]
    df = loader(cfg[spec.config_section]["raw_path"])
    _, X_test, _, _ = prepare_data(df, cfg, args.dataset)

    root = find_project_root()
    results: dict[str, dict] = {}
    for name in MODEL_NAMES:
        path = Path(root / "models" / f"{args.dataset}_{name}.joblib")
        if not path.exists():
            print(f"Skipping {name}: {path.name} not found (run the pipeline first)")
            continue
        model = joblib.load(path)
        results[name] = {
            **single_row_latency_ms(model, X_test, args.requests),
            "batch_rows_per_second": batch_rows_per_second(model, X_test),
        }
        print(name, results[name], flush=True)
    if results:
        out = save_json(results, root / "reports" / "results" / f"latency_{args.dataset}.json")
        print("Wrote", out)


if __name__ == "__main__":
    main()
