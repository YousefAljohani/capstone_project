"""NVIDIA Kumo Tabular: build a context, score rows, and save results like the other models.

Kumo is not trained. It reads labeled rows (the "context") and predicts new rows in one forward
pass. It reuses `prepare_data`, so it is scored on exactly the same test set as the other models.

    uv sync --extra kumo
    uv run python -m fraud_detection.kumo --dataset paysim          # 7 raw features
    uv run python -m fraud_detection.kumo --dataset paysim --engineered

Use a GPU (Colab T4 works). `sdm` and `torch` are imported only when Kumo is actually run.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraud_detection.config import DEFAULT_CONFIG, find_project_root, load_config
from fraud_detection.data import DATASETS
from fraud_detection.evaluate import save_json
from fraud_detection.features import class_balance, get_spec, prepare_data, split_data
from fraud_detection.metrics import evaluate_scores, false_alarms_at_recall, report

DEFAULT_KUMO: dict[str, Any] = {
    "size": "small",
    "num_estimators": 4,
    "context_rows": 20_000,
    "fraud_share": 0.10,
    "context_seed": 0,
    "batch_size": 20_000,
    "validation_normals": 50_000,
    "engineered_features": False,
}


def add_error_features(X: pd.DataFrame) -> pd.DataFrame:
    """PaySim only: how far each balance is from what the amount says it should be.

    Computed from the transaction's own values (no label information), so it is not leakage.
    """
    needed = {"amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"}
    if not needed <= set(X.columns):
        raise ValueError("Error features need the PaySim balance columns")
    X = X.copy()
    X["errorOrig"] = X["newbalanceOrig"] + X["amount"] - X["oldbalanceOrg"]
    X["errorDest"] = X["oldbalanceDest"] + X["amount"] - X["newbalanceDest"]
    return X


def build_context(
    X: pd.DataFrame, y: pd.Series, n_total: int, fraud_share: float, seed: int = 0
) -> tuple[pd.DataFrame, pd.Series]:
    """Sample a context of REAL rows with a chosen share of frauds (no synthetic rows)."""
    rng = np.random.RandomState(seed)
    frauds = np.where(y.to_numpy() == 1)[0]
    normals = np.where(y.to_numpy() == 0)[0]
    n_fraud = min(int(n_total * fraud_share), len(frauds))
    idx = np.concatenate(
        [
            rng.choice(frauds, n_fraud, replace=False),
            rng.choice(normals, min(n_total - n_fraud, len(normals)), replace=False),
        ]
    )
    rng.shuffle(idx)
    return X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)


def validation_sample(
    X: pd.DataFrame, y: pd.Series, n_normals: int, seed: int = 1
) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """All frauds + a sample of normal rows, with weights that scale counts back to full size."""
    rng = np.random.RandomState(seed)
    frauds = np.where(y.to_numpy() == 1)[0]
    normals = np.where(y.to_numpy() == 0)[0]
    weight = 1.0
    if len(normals) > n_normals:
        weight = len(normals) / n_normals
        normals = rng.choice(normals, n_normals, replace=False)
    idx = np.concatenate([frauds, normals])
    rng.shuffle(idx)
    w = np.where(y.to_numpy()[idx] == 1, 1.0, weight)
    return X.iloc[idx], y.iloc[idx], w


def fraud_column(probs: pd.DataFrame) -> np.ndarray:
    """Pick the class-1 probability by its column LABEL (Kumo may return columns as 1, 0)."""
    for col in probs.columns:
        if str(col).split(".")[0] == "1":
            return probs[col].to_numpy()
    raise ValueError(f"No class-1 column in {list(probs.columns)}")


class KumoScorer:
    """Fit Kumo Tabular on a context once, then score query rows in batches."""

    def __init__(
        self,
        size: str = "small",
        num_estimators: int = 4,
        batch_size: int = 20_000,
        device: str | None = None,
    ):
        import sdm
        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = sdm.models.KumoTabular(task="classification", size=size, device=self.device)
        self.num_estimators = num_estimators
        self.batch_size = batch_size
        self.fit_seconds = 0.0
        self.predict_seconds = 0.0
        self._table = None
        self._n_ctx = 0

    def score(
        self,
        X_context: pd.DataFrame,
        y_context: pd.Series,
        X_query: pd.DataFrame,
        categorical: tuple[str, ...] = (),
    ) -> np.ndarray:
        """Return P(fraud) for every row of X_query."""
        import sdm
        import torch

        # One table (context + queries) keeps the category encoding identical everywhere.
        data = pd.concat([X_context, X_query], ignore_index=True)
        for col in categorical:
            data[col] = data[col].astype(str)
        data["target"] = np.concatenate([y_context.to_numpy(), np.zeros(len(X_query), dtype=int)])
        stypes = {c: "numerical" for c in X_context.columns}
        stypes.update({c: "categorical" for c in categorical})
        stypes["target"] = "categorical"
        table = sdm.TableTensor.from_pandas(data, stypes=stypes, device=self.device)

        n_ctx = len(X_context)
        start = time.time()
        self.model.fit(
            table[:n_ctx].drop_columns("target"),
            table[:n_ctx, "target"],
            num_estimators=self.num_estimators,
        )
        self.fit_seconds = time.time() - start

        out, start = [], time.time()
        for lo in range(n_ctx, len(table), self.batch_size):
            hi = min(lo + self.batch_size, len(table))
            with torch.no_grad():
                probs = self.model.predict(table[lo:hi].drop_columns("target"))
            out.append(fraud_column(probs.to_pandas()))
        self.predict_seconds = time.time() - start
        self._table, self._n_ctx = table, n_ctx
        return np.concatenate(out)

    def latency_ms(self, n_requests: int = 100, warmup: int = 5) -> dict:
        """One-row predict calls with the context already fitted (like an API request)."""
        import torch

        times = []
        for i in range(n_requests + warmup):
            row = self._table[self._n_ctx + i : self._n_ctx + i + 1].drop_columns("target")
            if self.device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                self.model.predict(row)
            if self.device == "cuda":
                torch.cuda.synchronize()
            if i >= warmup:
                times.append((time.perf_counter() - t0) * 1000)
        return {
            "p50_ms": round(float(np.percentile(times, 50)), 2),
            "p95_ms": round(float(np.percentile(times, 95)), 2),
            "requests": len(times),
            "device": self.device,
        }


def run_kumo(
    df: pd.DataFrame,
    cfg: dict,
    dataset: str = "paysim",
    engineered: bool | None = None,
    scorer: Any = None,
    results_dir: str | Path | None = None,
) -> dict:
    """Split like the other models, score validation + test with Kumo, save one JSON.

    The threshold is chosen on validation only. `test` uses 0.5 (same rule as the other models'
    table); `test_tuned_threshold` uses the validation threshold (what Kumo should be judged on).
    """
    kcfg = {**DEFAULT_KUMO, **cfg.get("kumo", {})}
    if engineered is None:
        engineered = bool(kcfg["engineered_features"])
    seed = cfg.get("seed", 42)
    spec = get_spec(dataset)

    X_train, X_test, y_train, y_test = prepare_data(df, cfg, dataset)  # the team's split
    if engineered:
        X_train, X_test = add_error_features(X_train), add_error_features(X_test)

    # same rule as the outer split: random + stratified, or the latest rows if chronological
    time_column = spec.time_column if cfg.get("training", {}).get("chronological_split") else None
    X_fit, X_val, y_fit, y_val = split_data(
        X_train, y_train, test_size=0.2, seed=seed, chronological_by=time_column
    )
    if y_val.sum() == 0:
        raise ValueError("The validation split has no frauds: cannot choose a threshold")
    ev_X, ev_y, weights = validation_sample(X_val, y_val, kcfg["validation_normals"])
    ctx_X, ctx_y = build_context(
        X_fit, y_fit, kcfg["context_rows"], kcfg["fraud_share"], kcfg["context_seed"]
    )

    if scorer is None:
        scorer = KumoScorer(kcfg["size"], kcfg["num_estimators"], kcfg["batch_size"])
    queries = pd.concat([ev_X, X_test], ignore_index=True)
    scores = scorer.score(ctx_X, ctx_y, queries, categorical=spec.categorical)
    val_scores, test_scores = scores[: len(ev_X)], scores[len(ev_X) :]

    validation = report(ev_y, val_scores, weights)
    validation["FA_at_99recall"] = false_alarms_at_recall(ev_y, val_scores, weights)
    threshold = validation["threshold"]

    model_key = "kumo_eng" if engineered else "kumo"
    result = {
        "tuning": {
            "model": model_key,
            "dataset": dataset,
            "imbalance": "none (real-row context)",
            "cv_folds": 0,  # no training and no cross-validation
            "n_iter": 0,
            "scoring": "average_precision",
            "cv_pr_auc_mean": validation["PR_AUC"],  # PR-AUC on the weighted validation sample
            "cv_pr_auc_std": None,
            "best_params": {
                k: kcfg[k] for k in ("size", "num_estimators", "context_rows", "fraud_share")
            },
            "train_rows": int(len(ctx_y)),
            "train_frauds": int(ctx_y.sum()),
            "fit_seconds": round(scorer.fit_seconds, 1),
        },
        "test": evaluate_scores(y_test, test_scores, 0.5),
        "test_tuned_threshold": {
            **evaluate_scores(y_test, test_scores, threshold),
            "FA_at_99recall": false_alarms_at_recall(y_test, test_scores),
        },
        "validation": validation,
        "data": {"train": class_balance(y_train), "test": class_balance(y_test)},
        "kumo": {
            "features": list(X_test.columns),
            "context_seed": kcfg["context_seed"],
            "predict_seconds": round(scorer.predict_seconds, 1),
            "latency": scorer.latency_ms(),
        },
    }
    if results_dir is not None:
        save_json(result, Path(results_dir) / f"{dataset}_{model_key}.json")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Kumo Tabular and save its results")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--dataset", choices=list(DATASETS), default="paysim")
    parser.add_argument("--engineered", action="store_true", help="add the 2 PaySim error features")
    args = parser.parse_args()

    cfg = load_config(args.config)
    spec = get_spec(args.dataset)
    _, loader = DATASETS[args.dataset]
    df = loader(cfg[spec.config_section]["raw_path"])
    engineered = args.engineered and args.dataset == "paysim"
    out = find_project_root() / "reports" / "results"
    result = run_kumo(df, cfg, args.dataset, engineered=engineered, results_dir=out)
    print("validation:", result["validation"])
    print("test @0.5:", result["test"])
    print("test @validation threshold:", result["test_tuned_threshold"])
    print("latency:", result["kumo"]["latency"])


if __name__ == "__main__":
    main()
