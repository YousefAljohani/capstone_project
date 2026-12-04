"""Tests for Kumo helpers and the run, with a fake scorer (no GPU, no downloads)."""

import json

import numpy as np
import pandas as pd
import pytest

from fraud_detection.config import load_config
from fraud_detection.data import PAYSIM_COLUMNS, PAYSIM_TARGET
from fraud_detection.evaluate import evaluate
from fraud_detection.features import prepare_data
from fraud_detection.kumo import (
    DEFAULT_KUMO,
    add_error_features,
    build_context,
    fraud_column,
    run_kumo,
    validation_sample,
)
from fraud_detection.metrics import evaluate_scores, false_alarms_at_recall, report
from fraud_detection.report import load_results


@pytest.fixture
def paysim_df() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n = 400
    df = pd.DataFrame(rng.uniform(0, 10_000, size=(n, len(PAYSIM_COLUMNS))), columns=PAYSIM_COLUMNS)
    df["step"] = rng.permutation(n)  # frauds spread over time, like the real data
    df["type"] = rng.choice(["PAYMENT", "TRANSFER", "CASH_OUT"], n)
    df["nameOrig"] = [f"C{i}" for i in range(n)]
    df["nameDest"] = [f"M{i}" for i in range(n)]
    df["isFlaggedFraud"] = 0
    df[PAYSIM_TARGET] = [0] * 360 + [1] * 40
    df.loc[df[PAYSIM_TARGET] == 1, "amount"] += 50_000
    return df


class FakeScorer:
    """Stands in for KumoScorer: probability grows with the amount."""

    fit_seconds = 0.1
    predict_seconds = 0.2

    def score(self, X_context, y_context, X_query, categorical=()):
        assert set(categorical) == {"type"}
        return (X_query["amount"] / X_query["amount"].max()).to_numpy()

    def latency_ms(self):
        return {"p50_ms": 1.0, "p95_ms": 2.0, "requests": 3, "device": "fake"}


def test_error_features_need_paysim_columns(paysim_df):
    X = add_error_features(
        paysim_df[["amount", "oldbalanceOrg", "newbalanceOrig"]].assign(
            oldbalanceDest=1.0, newbalanceDest=2.0
        )
    )
    assert {"errorOrig", "errorDest"} <= set(X.columns)
    with pytest.raises(ValueError):
        add_error_features(pd.DataFrame({"a": [1]}))


def test_build_context_share_seed_and_limits(paysim_df):
    X, y = paysim_df[["amount", "step"]], paysim_df[PAYSIM_TARGET]
    cX, cy = build_context(X, y, n_total=50, fraud_share=0.10, seed=1)
    assert len(cX) == len(cy) == 50 and cy.sum() == 5
    pd.testing.assert_frame_equal(cX, build_context(X, y, 50, 0.10, seed=1)[0])
    # asking for more frauds than exist keeps all of them
    assert build_context(X, y, n_total=200, fraud_share=0.9, seed=1)[1].sum() == 40


def test_validation_sample_weights_scale_back(paysim_df):
    X, y = paysim_df[["amount"]], paysim_df[PAYSIM_TARGET]
    ev_X, ev_y, w = validation_sample(X, y, n_normals=36)
    assert ev_y.sum() == 40 and (ev_y == 0).sum() == 36
    assert w[ev_y.to_numpy() == 0].sum() == pytest.approx(360)  # 36 rows stand for 360


def test_fraud_column_uses_label_not_position():
    assert fraud_column(pd.DataFrame({"1": [0.9, 0.2], "0": [0.1, 0.8]})).tolist() == [0.9, 0.2]
    with pytest.raises(ValueError):
        fraud_column(pd.DataFrame({"a": [1]}))


def test_report_counts_and_weights():
    y = np.array([1, 1, 0, 0, 0, 0])
    score = np.array([0.9, 0.4, 0.8, 0.1, 0.1, 0.1])
    r = report(y, score, threshold=0.5)
    assert (r["Frauds_caught"], r["False_alarms"]) == (1, 1)
    w = np.array([1, 1, 10, 10, 10, 10])
    assert report(y, score, weights=w, threshold=0.5)["False_alarms"] == 10
    assert false_alarms_at_recall(y, score, target=1.0) == 1


@pytest.mark.parametrize("engineered", [False, True])
def test_run_kumo_saves_results_the_report_can_read(paysim_df, tmp_path, engineered):
    cfg = {
        "seed": 42,
        "training": {"test_size": 0.25},
        "kumo": {"context_rows": 100, "fraud_share": 0.1, "validation_normals": 40},
    }
    result = run_kumo(
        paysim_df, cfg, "paysim", engineered=engineered, scorer=FakeScorer(), results_dir=tmp_path
    )
    key = "kumo_eng" if engineered else "kumo"
    saved = json.loads((tmp_path / f"paysim_{key}.json").read_text())
    assert saved["test"]["threshold"] == 0.5
    assert saved["test_tuned_threshold"]["threshold"] == saved["validation"]["threshold"]
    assert ("errorOrig" in saved["kumo"]["features"]) is engineered
    assert "nameOrig" not in saved["kumo"]["features"]
    # same test set as the baselines: prepare_data's split (stratified, seed 42)
    assert saved["data"]["test"]["rows"] == 100 and saved["data"]["test"]["frauds"] == 10
    df = load_results(tmp_path)  # report.py reads it like any other model
    assert list(df["model"]) == [key] and result["test"]["pr_auc"] > 0.9


def test_evaluate_scores_matches_the_teams_evaluate():
    rng = np.random.default_rng(0)
    y = pd.Series(rng.integers(0, 2, 200))
    proba = rng.random(200)

    class Model:
        def predict_proba(self, X):
            return np.column_stack([1 - proba, proba])

    for thr in (0.5, 0.8):
        assert evaluate_scores(y, proba, thr) == evaluate(
            Model(), pd.DataFrame(index=y.index), y, thr
        )


def test_kumo_section_of_the_real_config_is_valid():
    kcfg = load_config()["kumo"]
    assert set(kcfg) <= set(DEFAULT_KUMO)  # no typo'd key that would be silently ignored
    assert 0 < kcfg["fraud_share"] < 1 and kcfg["context_rows"] <= 60_000  # Kumo's trained range
    assert kcfg["num_estimators"] >= 1 and kcfg["size"] in ("small", "medium", "large")


@pytest.mark.parametrize("chronological", [False, True])
def test_run_kumo_follows_the_real_training_settings(paysim_df, tmp_path, chronological):
    """Real configs/config.yaml (dedup, test_size, seed) -> same test set as prepare_data."""
    cfg = load_config()
    cfg["training"] = {**cfg["training"], "chronological_split": chronological}
    result = run_kumo(paysim_df, cfg, "paysim", scorer=FakeScorer(), results_dir=tmp_path)
    _, _, _, y_test = prepare_data(paysim_df, cfg, "paysim")
    assert result["data"]["test"]["rows"] == len(y_test)
    assert result["data"]["test"]["frauds"] == int(y_test.sum())


def test_run_kumo_refuses_a_validation_split_without_frauds(paysim_df, tmp_path):
    cfg = load_config()
    paysim_df = paysim_df.assign(step=np.arange(len(paysim_df)))  # frauds all at the end
    cfg["training"] = {**cfg["training"], "chronological_split": True}
    with pytest.raises(ValueError, match="no frauds"):
        run_kumo(paysim_df, cfg, "paysim", scorer=FakeScorer(), results_dir=tmp_path)
