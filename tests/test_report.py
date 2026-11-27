"""Tests for the report tables/charts and the latency helper (fake data, no downloads)."""

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from fraud_detection.latency import batch_rows_per_second, single_row_latency_ms
from fraud_detection.report import load_results, plot_model_comparison, write_summary_table


def _fake_result(pr_auc: float) -> dict:
    test = {"pr_auc": pr_auc, "precision": 0.5, "recall": 0.8, "f1": 0.6, "tp": 8, "fp": 8, "fn": 2}
    tuning = {"cv_pr_auc_mean": 0.7, "cv_folds": 3, "n_iter": 2, "fit_seconds": 1.0}
    return {"test": test, "tuning": tuning}


def test_summary_table_and_chart(tmp_path):
    for model, score in [("logistic_regression", 0.6), ("xgboost", 0.8)]:
        (tmp_path / f"creditcard_{model}.json").write_text(json.dumps(_fake_result(score)))
    df = load_results(tmp_path)
    assert len(df) == 2
    table = write_summary_table(df, tmp_path / "summary.md").read_text()
    assert "XGBoost" in table and "8 of 10" in table
    assert plot_model_comparison(df, tmp_path / "chart.png").stat().st_size > 0


def test_latency_helpers():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 3)), columns=["a", "b", "c"])
    model = LogisticRegression().fit(X, rng.integers(0, 2, 300))
    result = single_row_latency_ms(model, X, n_requests=20, warmup=2)
    assert result["requests"] == 20 and result["p95_ms"] >= result["p50_ms"] > 0
    assert batch_rows_per_second(model, X, batch_size=100) > 0
