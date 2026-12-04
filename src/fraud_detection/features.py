"""Prepare the data for training: split it and describe how to scale it.

Scaling and class-imbalance handling (SMOTE) are NOT done here on purpose. They live inside
the model pipeline (see train.py), so during tuning they are fitted on the training folds
only and never see validation or test rows. That is what prevents data leakage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from fraud_detection.data import FEATURE_COLUMNS, PAYSIM_COLUMNS, PAYSIM_TARGET, TARGET_COLUMN


@dataclass(frozen=True)
class DatasetSpec:
    """What we need to know about a dataset to prepare it."""

    name: str
    config_section: str  # section of configs/config.yaml
    target: str
    time_column: str  # used for the optional chronological split
    log_scale: tuple[str, ...]  # skewed money columns: log1p, then standardise
    scale: tuple[str, ...]  # other numeric columns: standardise
    categorical: tuple[str, ...]  # one-hot encoded
    drop: tuple[str, ...]  # not used as features


DATASET_SPECS: dict[str, DatasetSpec] = {
    "creditcard": DatasetSpec(
        name="creditcard",
        config_section="data",
        target=TARGET_COLUMN,
        time_column="Time",
        log_scale=("Amount",),
        scale=tuple(c for c in FEATURE_COLUMNS if c != "Amount"),  # Time and V1-V28
        categorical=(),
        drop=(),
    ),
    "paysim": DatasetSpec(
        name="paysim",
        config_section="paysim_data",
        target=PAYSIM_TARGET,
        time_column="step",
        log_scale=("amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"),
        scale=("step",),
        categorical=("type",),
        # Account names are IDs (thousands of unique values) and isFlaggedFraud is the
        # simulator's own rule-based flag, so a model using them would not generalise.
        drop=("nameOrig", "nameDest", "isFlaggedFraud"),
    ),
}


def get_spec(dataset: str) -> DatasetSpec:
    if dataset not in DATASET_SPECS:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose from {sorted(DATASET_SPECS)}")
    return DATASET_SPECS[dataset]


def feature_columns(spec: DatasetSpec) -> list[str]:
    """Columns the model is allowed to see (everything except the target and dropped IDs)."""
    all_columns = FEATURE_COLUMNS if spec.name == "creditcard" else PAYSIM_COLUMNS
    return [c for c in all_columns if c != spec.target and c not in spec.drop]


def class_balance(y: pd.Series) -> dict[str, float]:
    """Rows, frauds and fraud rate, to check that a split kept the real fraud rate."""
    fraud = int(y.sum())
    return {"rows": int(len(y)), "frauds": fraud, "fraud_rate": fraud / len(y)}


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    seed: int = 42,
    chronological_by: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split into train and test while keeping the original fraud rate in both.

    Default is a stratified random split. With `chronological_by` (a time column), the
    latest rows become the test set, which mimics predicting future transactions.
    """
    if chronological_by is None:
        return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)

    order = X[chronological_by].to_numpy().argsort(kind="stable")
    n_test = int(round(len(X) * test_size))
    train_idx, test_idx = order[:-n_test], order[-n_test:]
    return X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]


def prepare_data(
    df: pd.DataFrame, cfg: dict, dataset: str = "creditcard"
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Remove duplicates, split into train and test, and return X_train, X_test, y_train, y_test.

    The features are returned UNSCALED: scaling happens inside the model pipeline so it is
    fitted on the training folds only.
    """
    spec = get_spec(dataset)
    settings = cfg.get("training", {})

    if settings.get("drop_duplicates", True):
        df = df.drop_duplicates().reset_index(drop=True)

    X = df[feature_columns(spec)]
    y = df[spec.target]
    return split_data(
        X,
        y,
        test_size=settings.get("test_size", 0.2),
        seed=cfg.get("seed", 42),
        chronological_by=spec.time_column if settings.get("chronological_split") else None,
    )


def downsample_majority(
    X: pd.DataFrame, y: pd.Series, max_rows: int | None, seed: int = 42
) -> tuple[pd.DataFrame, pd.Series]:
    """Keep every fraud row and a random sample of the rest, up to `max_rows` in total.

    Only used on the TRAINING data of very large datasets (PaySim) to keep tuning fast.
    The test set is never touched.
    """
    if max_rows is None or len(X) <= max_rows:
        return X, y
    rng = np.random.default_rng(seed)
    fraud_idx = np.flatnonzero(y.to_numpy() == 1)
    normal_idx = np.flatnonzero(y.to_numpy() == 0)
    n_normal = max(max_rows - len(fraud_idx), 0)
    keep = np.sort(np.concatenate([fraud_idx, rng.choice(normal_idx, n_normal, replace=False)]))
    return X.iloc[keep], y.iloc[keep]


def build_preprocessor(spec: DatasetSpec) -> ColumnTransformer:
    """Scaling and encoding. Fitted on whatever data it is given (the training fold)."""
    log_then_scale = Pipeline(
        [
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )
    transformers: list[tuple] = []
    if spec.log_scale:
        transformers.append(("money", log_then_scale, list(spec.log_scale)))
    if spec.scale:
        transformers.append(("numeric", StandardScaler(), list(spec.scale)))
    if spec.categorical:
        transformers.append(
            ("categorical", OneHotEncoder(handle_unknown="ignore"), list(spec.categorical))
        )
    # Anything not listed above is dropped.
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
