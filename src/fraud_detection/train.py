"""Train and tune the models: Logistic Regression, Random Forest and XGBoost (+ optional TabM
and Kumo-Tabular).

Every model sits in one pipeline: scaling -> SMOTE -> classifier. During tuning the whole
pipeline is fitted on the training folds only, so scaling and SMOTE never see the validation
fold (which keeps the real fraud rate). The best settings are picked by PR-AUC.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from xgboost import XGBClassifier

from fraud_detection.features import DatasetSpec, build_preprocessor, downsample_majority, get_spec

CORE_MODELS = ("logistic_regression", "random_forest", "xgboost")
OPTIONAL_MODELS = ("tabm", "kumo")  # need extra packages: uv sync --extra tabm / --extra kumo
# Foundation models that are not trained on our data: they read real example rows as context,
# so SMOTE (synthetic frauds) and class weights are never applied to them.
IN_CONTEXT_MODELS = ("kumo",)
MODEL_NAMES = CORE_MODELS + OPTIONAL_MODELS

# Used when a setting is missing from configs/config.yaml (section `training`)
DEFAULT_SETTINGS: dict[str, Any] = {
    "cv_folds": 5,
    "n_iter": 20,
    "scoring": "average_precision",
    "imbalance": "smote",
    "smote_ratio": 0.1,
    "smote_k": 5,
    "n_jobs": -1,
    "max_train_rows": {"creditcard": None, "paysim": 500_000},
}


def training_settings(cfg: dict, **overrides: Any) -> dict[str, Any]:
    """Settings from the config, filled with defaults, then changed by any overrides."""
    settings = {**DEFAULT_SETTINGS, **cfg.get("training", {})}
    settings.update({k: v for k, v in overrides.items() if v is not None})
    if settings["imbalance"] not in ("smote", "class_weight", "none"):
        raise ValueError("imbalance must be 'smote', 'class_weight' or 'none'")
    return settings


def _n_jobs(value: int) -> int:
    """Turn -1 into the real number of cores (the models need a positive number)."""
    return (os.cpu_count() or 1) if value == -1 else value


def make_estimator(
    model_name: str, settings: dict[str, Any], seed: int, scale_pos_weight: float = 1.0
):
    """The classifier alone, with the class-weight option applied if chosen."""
    weighted = settings["imbalance"] == "class_weight"
    threads = _n_jobs(settings["n_jobs"])
    if model_name == "logistic_regression":
        return LogisticRegression(
            max_iter=2000, class_weight="balanced" if weighted else None, random_state=seed
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced_subsample" if weighted else None,
            n_jobs=threads,
            random_state=seed,
        )
    if model_name == "xgboost":
        return XGBClassifier(
            tree_method="hist",
            eval_metric="aucpr",
            scale_pos_weight=scale_pos_weight if weighted else 1.0,
            n_jobs=threads,
            random_state=seed,
        )
    if model_name == "tabm":
        from fraud_detection.tabm_model import TabMClassifier

        return TabMClassifier(pos_weight=scale_pos_weight if weighted else 1.0, random_state=seed)
    if model_name == "kumo":
        from fraud_detection.kumo_model import KumoTabularClassifier

        return KumoTabularClassifier(random_state=seed)
    raise ValueError(f"Unknown model '{model_name}'. Choose from {MODEL_NAMES}")


def build_pipeline(
    model_name: str,
    spec: DatasetSpec,
    settings: dict[str, Any],
    seed: int = 42,
    scale_pos_weight: float = 1.0,
) -> Pipeline:
    """scaling -> (SMOTE) -> classifier. SMOTE only acts while fitting, never when predicting."""
    steps: list[tuple[str, Any]] = [("prep", build_preprocessor(spec))]
    if settings["imbalance"] == "smote" and model_name not in IN_CONTEXT_MODELS:
        smote = SMOTE(
            sampling_strategy=settings["smote_ratio"],
            k_neighbors=settings["smote_k"],
            random_state=seed,
        )
        steps.append(("smote", smote))
    steps.append(("model", make_estimator(model_name, settings, seed, scale_pos_weight)))
    return Pipeline(steps)


def param_space(model_name: str) -> dict[str, Any]:
    """The settings the random search tries (names start with `model__`)."""
    if model_name == "logistic_regression":
        return {"model__C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]}
    if model_name == "random_forest":
        return {
            "model__n_estimators": randint(100, 400),
            "model__max_depth": [8, 12, 16, 24, None],
            "model__min_samples_leaf": randint(1, 10),
            "model__max_features": ["sqrt", 0.3, 0.5],
            "model__max_samples": [0.3, 0.5, 0.7],  # share of rows each tree sees (faster)
        }
    if model_name == "xgboost":
        return {
            "model__n_estimators": randint(150, 500),
            "model__max_depth": randint(3, 9),
            "model__learning_rate": loguniform(0.03, 0.3),
            "model__subsample": uniform(0.6, 0.4),  # 0.6 to 1.0
            "model__colsample_bytree": uniform(0.5, 0.5),  # 0.5 to 1.0
            "model__min_child_weight": randint(1, 10),
            "model__reg_lambda": loguniform(0.1, 10),
        }
    if model_name == "tabm":
        return {
            "model__n_blocks": [1, 2, 3],
            "model__d_block": [128, 256, 512],
            "model__dropout": uniform(0.0, 0.3),
            "model__lr": loguniform(5e-4, 3e-3),
            "model__weight_decay": loguniform(1e-4, 1e-2),
            "model__epochs": [8, 12, 16],
        }
    if model_name == "kumo":
        # Nothing is trained, so there is nothing to tune: one setting, scored with CV.
        return {"model__max_context": [30_000]}
    raise ValueError(f"Unknown model '{model_name}'. Choose from {MODEL_NAMES}")


def _grid_size(space: dict[str, Any]) -> int | None:
    """Number of combinations if every setting is a plain list, else None."""
    if all(isinstance(v, list) for v in space.values()):
        return int(np.prod([len(v) for v in space.values()]))
    return None


@dataclass
class TuneResult:
    """What a tuning run produces."""

    model_name: str
    dataset: str
    settings: dict[str, Any]
    best_estimator: Pipeline
    best_params: dict[str, Any]
    cv_pr_auc_mean: float
    cv_pr_auc_std: float
    cv_results: pd.DataFrame
    fit_seconds: float
    train_rows: int
    train_frauds: int

    def summary(self) -> dict[str, Any]:
        """Small, JSON-friendly description of the run."""
        return {
            "model": self.model_name,
            "dataset": self.dataset,
            "imbalance": self.settings["imbalance"],
            "smote_ratio": self.settings["smote_ratio"]
            if self.settings["imbalance"] == "smote"
            else None,
            "cv_folds": self.settings["cv_folds"],
            "n_iter": int(len(self.cv_results)),
            "scoring": self.settings["scoring"],
            "cv_pr_auc_mean": round(self.cv_pr_auc_mean, 4),
            "cv_pr_auc_std": round(self.cv_pr_auc_std, 4),
            "best_params": {
                k.removeprefix("model__"): _plain(v) for k, v in self.best_params.items()
            },
            "train_rows": self.train_rows,
            "train_frauds": self.train_frauds,
            "fit_seconds": round(self.fit_seconds, 1),
        }


def _plain(value: Any) -> Any:
    """Numpy numbers -> normal Python numbers so they can be saved as JSON."""
    return value.item() if isinstance(value, np.generic) else value


def tune_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cfg: dict,
    model_name: str,
    dataset: str = "creditcard",
    **overrides: Any,
) -> TuneResult:
    """Random search with stratified cross-validation, scored by PR-AUC."""
    settings = training_settings(cfg, **overrides)
    if model_name in IN_CONTEXT_MODELS:
        settings["imbalance"] = "none"
    seed = cfg.get("seed", 42)
    spec = get_spec(dataset)

    max_rows = settings["max_train_rows"].get(dataset)
    X_fit, y_fit = downsample_majority(X_train, y_train, max_rows, seed)

    n_fraud = int(y_fit.sum())
    pipeline = build_pipeline(
        model_name, spec, settings, seed, scale_pos_weight=(len(y_fit) - n_fraud) / max(n_fraud, 1)
    )
    space = param_space(model_name)
    n_iter = min(settings["n_iter"], _grid_size(space) or settings["n_iter"])

    # Linear model is single-threaded: run folds in parallel. The tree models use all cores
    # inside each fit instead, so the search itself runs one fit at a time.
    search_jobs = _n_jobs(settings["n_jobs"]) if model_name == "logistic_regression" else 1
    search = RandomizedSearchCV(
        pipeline,
        space,
        n_iter=n_iter,
        scoring=settings["scoring"],
        cv=StratifiedKFold(settings["cv_folds"], shuffle=True, random_state=seed),
        n_jobs=search_jobs,
        random_state=seed,
        refit=True,
        error_score="raise",
    )
    start = time.time()
    search.fit(X_fit, y_fit)
    elapsed = time.time() - start

    results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    best = search.best_index_
    return TuneResult(
        model_name=model_name,
        dataset=dataset,
        settings=settings,
        best_estimator=search.best_estimator_,
        best_params=search.best_params_,
        cv_pr_auc_mean=float(search.cv_results_["mean_test_score"][best]),
        cv_pr_auc_std=float(search.cv_results_["std_test_score"][best]),
        cv_results=results,
        fit_seconds=elapsed,
        train_rows=len(y_fit),
        train_frauds=n_fraud,
    )


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cfg: dict,
    model_name: str = "xgboost",
    dataset: str = "creditcard",
    **overrides: Any,
) -> Pipeline:
    """Tune one model and return the best fitted pipeline."""
    return tune_model(X_train, y_train, cfg, model_name, dataset, **overrides).best_estimator


def save_model(model: Pipeline, path: str | Path) -> Path:
    """Save a fitted model (the models/ folder is not committed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path
