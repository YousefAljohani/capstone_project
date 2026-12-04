"""Tests for preprocessing, training and evaluation, on small fake data (no downloads)."""

import numpy as np
import pandas as pd
import pytest

from fraud_detection.data import FEATURE_COLUMNS, PAYSIM_COLUMNS, PAYSIM_TARGET, TARGET_COLUMN
from fraud_detection.evaluate import evaluate
from fraud_detection.features import (
    DATASET_SPECS,
    class_balance,
    downsample_majority,
    feature_columns,
    prepare_data,
    split_data,
)
from fraud_detection.kumo_model import kumo_is_available, sample_context
from fraud_detection.tabm_model import tabm_is_available
from fraud_detection.train import CORE_MODELS, build_pipeline, training_settings, tune_model

FAST = {"cv_folds": 2, "n_iter": 2, "n_jobs": 1, "smote_k": 2, "smote_ratio": 0.5}


@pytest.fixture
def cfg() -> dict:
    return {"seed": 42, "training": {"drop_duplicates": True, "test_size": 0.25}}


@pytest.fixture
def big_df() -> pd.DataFrame:
    """200 rows, 20 frauds that are shifted so a model can learn something."""
    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.normal(size=(200, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    df[TARGET_COLUMN] = [0] * 180 + [1] * 20
    df.loc[df[TARGET_COLUMN] == 1, ["V1", "V2"]] += 3
    df["Amount"] = rng.uniform(0, 500, 200)
    df["Time"] = np.arange(200)
    return df


@pytest.fixture
def big_paysim_df() -> pd.DataFrame:
    rng = np.random.default_rng(2)
    n = 200
    df = pd.DataFrame(rng.uniform(0, 10_000, size=(n, len(PAYSIM_COLUMNS))), columns=PAYSIM_COLUMNS)
    df["step"] = np.arange(n)
    df["type"] = rng.choice(["PAYMENT", "TRANSFER", "CASH_OUT"], n)
    df["nameOrig"] = [f"C{i}" for i in range(n)]
    df["nameDest"] = [f"M{i}" for i in range(n)]
    df["isFlaggedFraud"] = 0
    df[PAYSIM_TARGET] = [0] * 180 + [1] * 20
    df.loc[df[PAYSIM_TARGET] == 1, "amount"] += 50_000
    return df


def test_split_keeps_fraud_rate(big_df, cfg):
    X_train, X_test, y_train, y_test = prepare_data(big_df, cfg, "creditcard")
    assert len(X_train) + len(X_test) == len(big_df)
    assert class_balance(y_train)["fraud_rate"] == pytest.approx(0.1, abs=0.01)
    assert class_balance(y_test)["fraud_rate"] == pytest.approx(0.1, abs=0.02)


def test_split_has_no_overlap(big_df, cfg):
    X_train, X_test, _, _ = prepare_data(big_df, cfg, "creditcard")
    assert set(X_train.index).isdisjoint(X_test.index)


def test_duplicates_are_removed(big_df, cfg):
    doubled = pd.concat([big_df, big_df.iloc[:10]], ignore_index=True)
    X_train, X_test, _, _ = prepare_data(doubled, cfg, "creditcard")
    assert len(X_train) + len(X_test) == len(big_df)


def test_target_not_in_features(big_df, cfg):
    X_train, _, _, _ = prepare_data(big_df, cfg, "creditcard")
    assert TARGET_COLUMN not in X_train.columns


def test_paysim_drops_ids_and_flag(big_paysim_df, cfg):
    X_train, _, _, _ = prepare_data(big_paysim_df, cfg, "paysim")
    for col in ("nameOrig", "nameDest", "isFlaggedFraud", PAYSIM_TARGET):
        assert col not in X_train.columns
    assert "type" in X_train.columns


def test_chronological_split_puts_latest_rows_in_test(big_df):
    X = big_df.drop(columns=TARGET_COLUMN)
    y = big_df[TARGET_COLUMN]
    X_train, X_test, _, _ = split_data(X, y, test_size=0.2, chronological_by="Time")
    assert X_train["Time"].max() < X_test["Time"].min()


def test_downsample_keeps_all_frauds_and_respects_limit(big_df):
    X = big_df.drop(columns=TARGET_COLUMN)
    y = big_df[TARGET_COLUMN]
    X_small, y_small = downsample_majority(X, y, max_rows=60)
    assert len(y_small) == 60
    assert y_small.sum() == y.sum()


def test_downsample_does_nothing_without_limit(big_df):
    X = big_df.drop(columns=TARGET_COLUMN)
    y = big_df[TARGET_COLUMN]
    assert len(downsample_majority(X, y, None)[0]) == len(X)


def test_feature_columns_match_specs():
    for spec in DATASET_SPECS.values():
        assert spec.target not in feature_columns(spec)


def test_training_settings_rejects_bad_imbalance():
    with pytest.raises(ValueError):
        training_settings({}, imbalance="magic")


def test_smote_is_only_applied_when_fitting(big_df, cfg):
    """SMOTE only adds training rows: N rows in at predict time give N predictions."""
    X_train, X_test, y_train, _ = prepare_data(big_df, cfg, "creditcard")
    settings = training_settings(cfg, **FAST)
    pipe = build_pipeline("logistic_regression", DATASET_SPECS["creditcard"], settings)
    pipe.fit(X_train, y_train)
    assert len(pipe.predict(X_test)) == len(X_test)


def test_scaler_is_fitted_on_training_data_only(big_df, cfg):
    X_train, X_test, y_train, _ = prepare_data(big_df, cfg, "creditcard")
    settings = training_settings(cfg, **FAST)
    pipe = build_pipeline("logistic_regression", DATASET_SPECS["creditcard"], settings)
    pipe.fit(X_train, y_train)
    scaler = pipe.named_steps["prep"].named_transformers_["numeric"]
    assert scaler.mean_[list(DATASET_SPECS["creditcard"].scale).index("V1")] == pytest.approx(
        X_train["V1"].mean()
    )


@pytest.mark.parametrize("model_name", CORE_MODELS)
def test_each_model_tunes_and_evaluates(model_name, big_df, cfg):
    X_train, X_test, y_train, y_test = prepare_data(big_df, cfg, "creditcard")
    result = tune_model(X_train, y_train, cfg, model_name, "creditcard", **FAST)
    assert 0 <= result.cv_pr_auc_mean <= 1
    metrics = evaluate(result.best_estimator, X_test, y_test)
    assert metrics["tp"] + metrics["fn"] == y_test.sum()
    assert metrics["pr_auc"] > metrics["baseline_pr_auc"]


@pytest.mark.parametrize("imbalance", ["class_weight", "none"])
def test_other_imbalance_options_run(imbalance, big_df, cfg):
    X_train, _, y_train, _ = prepare_data(big_df, cfg, "creditcard")
    result = tune_model(X_train, y_train, cfg, "xgboost", "creditcard", imbalance=imbalance, **FAST)
    assert result.summary()["smote_ratio"] is None


def test_paysim_path_runs(big_paysim_df, cfg):
    X_train, X_test, y_train, y_test = prepare_data(big_paysim_df, cfg, "paysim")
    result = tune_model(X_train, y_train, cfg, "xgboost", "paysim", **FAST)
    assert evaluate(result.best_estimator, X_test, y_test)["pr_auc"] > 0


@pytest.mark.skipif(
    not tabm_is_available(), reason="TabM extra not installed (uv sync --extra tabm)"
)
def test_tabm_tunes_and_evaluates(big_df, cfg):
    X_train, X_test, y_train, y_test = prepare_data(big_df, cfg, "creditcard")
    result = tune_model(X_train, y_train, cfg, "tabm", "creditcard", **FAST)
    metrics = evaluate(result.best_estimator, X_test, y_test)
    assert metrics["tp"] + metrics["fn"] == y_test.sum()
    assert metrics["pr_auc"] > metrics["baseline_pr_auc"]


def test_kumo_context_keeps_frauds_and_size():
    y = np.array([1] * 50 + [0] * 950)
    keep = sample_context(y, max_rows=200, seed=0)
    assert len(keep) == 200
    assert y[keep].sum() == 50  # every fraud kept
    assert len(sample_context(y, max_rows=5000)) == len(y)  # small data: everything kept


def test_kumo_context_caps_fraud_share():
    y = np.array([1] * 500 + [0] * 500)
    keep = sample_context(y, max_rows=100, seed=0)
    assert len(keep) == 100 and y[keep].sum() == 50


def test_kumo_pipeline_never_uses_smote(cfg):
    settings = training_settings(cfg)  # config default is SMOTE
    pipe = build_pipeline("kumo", DATASET_SPECS["creditcard"], settings)
    assert [name for name, _ in pipe.steps] == ["prep", "model"]


@pytest.mark.skipif(
    not kumo_is_available(), reason="Kumo extra not installed (uv sync --extra kumo)"
)
def test_kumo_reads_fraud_column_by_name(monkeypatch):
    """Kumo may return the class columns as ("1", "0"): the fraud score must still be picked."""
    import sdm
    import torch

    from fraud_detection.kumo_model import KumoTabularClassifier

    class FakeKumo:
        def predict(self, x):
            fraud = torch.full((len(x), 1), 0.9)
            return sdm.TableTensor.from_tensor(torch.cat([fraud, 1 - fraud], 1), columns=["1", "0"])

    clf = KumoTabularClassifier(max_context=50).fit(np.zeros((10, 3)), np.array([0] * 8 + [1] * 2))
    monkeypatch.setattr(clf, "_model", lambda: (FakeKumo(), "cpu"))
    assert np.allclose(clf.predict_proba(np.zeros((5, 3)))[:, 1], 0.9)


@pytest.mark.skipif(
    not kumo_is_available(), reason="Kumo extra not installed (uv sync --extra kumo)"
)
def test_kumo_predicts(big_df, cfg):
    X_train, X_test, y_train, y_test = prepare_data(big_df, cfg, "creditcard")
    result = tune_model(X_train, y_train, cfg, "kumo", "creditcard", cv_folds=2, n_jobs=1)
    assert result.summary()["imbalance"] == "none"
    metrics = evaluate(result.best_estimator, X_test, y_test)
    assert metrics["tp"] + metrics["fn"] == y_test.sum()
    assert metrics["pr_auc"] > metrics["baseline_pr_auc"]
