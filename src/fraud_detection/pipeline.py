"""Run the full pipeline: load -> split -> tune each model -> evaluate -> save results.

uv run python -m fraud_detection.pipeline                       # credit card, all 3 models
uv run python -m fraud_detection.pipeline --dataset paysim
uv run python -m fraud_detection.pipeline --models xgboost --n-iter 10 --cv-folds 3
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from fraud_detection.config import DEFAULT_CONFIG, find_project_root, load_config
from fraud_detection.data import DATASETS
from fraud_detection.evaluate import evaluate, metrics_table, save_json
from fraud_detection.features import class_balance, get_spec, prepare_data
from fraud_detection.train import CORE_MODELS, MODEL_NAMES, save_model, tune_model


def run_models(
    df: pd.DataFrame,
    cfg: dict,
    dataset: str = "creditcard",
    model_names: tuple[str, ...] | list[str] = CORE_MODELS,
    results_dir: str | Path | None = None,
    models_dir: str | Path | None = None,
    **overrides: Any,
) -> dict[str, dict]:
    """Split once, then tune and evaluate each model on the same split.

    Returns {model_name: {"tuning": ..., "test": ..., "data": ...}}. If `results_dir` is given,
    one small JSON per model is saved there; if `models_dir` is given, the fitted models too.
    """
    X_train, X_test, y_train, y_test = prepare_data(df, cfg, dataset)
    data_info = {"train": class_balance(y_train), "test": class_balance(y_test)}
    results: dict[str, dict] = {}

    for name in model_names:
        print(f"Tuning {name} on {dataset} ...", flush=True)
        tuned = tune_model(X_train, y_train, cfg, name, dataset, **overrides)
        test_metrics = evaluate(tuned.best_estimator, X_test, y_test)
        results[name] = {"tuning": tuned.summary(), "test": test_metrics, "data": data_info}
        print(
            f"  CV PR-AUC {tuned.cv_pr_auc_mean:.3f} | test PR-AUC {test_metrics['pr_auc']:.3f} "
            f"| {tuned.fit_seconds:.0f}s",
            flush=True,
        )
        if results_dir is not None:
            save_json(results[name], Path(results_dir) / f"{dataset}_{name}.json")
        if models_dir is not None:
            save_model(tuned.best_estimator, Path(models_dir) / f"{dataset}_{name}.joblib")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune and evaluate the fraud models")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--dataset", choices=list(DATASETS), default="creditcard")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(CORE_MODELS))
    parser.add_argument("--cv-folds", type=int, help="override training.cv_folds")
    parser.add_argument("--n-iter", type=int, help="override training.n_iter")
    parser.add_argument("--imbalance", choices=["smote", "class_weight", "none"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    spec = get_spec(args.dataset)
    _, loader = DATASETS[args.dataset]

    print("Step 1/3: Loading data")
    df = loader(cfg[spec.config_section]["raw_path"])

    print("Step 2/3: Preparing, tuning and evaluating")
    root = find_project_root()
    results = run_models(
        df,
        cfg,
        args.dataset,
        args.models,
        results_dir=root / "reports" / "results",
        models_dir=root / "models",
        cv_folds=args.cv_folds,
        n_iter=args.n_iter,
        imbalance=args.imbalance,
    )

    print("Step 3/3: Test results (threshold 0.5)")
    table = metrics_table({name: r["test"] for name, r in results.items()})
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
