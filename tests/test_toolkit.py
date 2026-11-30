import json

import joblib
import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier

from fraud_detection import toolkit as ft

FEATURES = [*ft.RAW_COLUMNS, "drain_ratio"]


def make_tx(**overrides) -> dict:
    tx = {
        "amount": 500.0,
        "oldbalanceOrg": 1_000.0,
        "oldbalanceDest": 0.0,
        "hour": 3,
        "is_transfer": 1,
    }
    return {**tx, **overrides}


@pytest.fixture
def main_model() -> dict:
    """A tiny boosted-tree model on fake data, saved in the same format as the main model."""
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(
        {
            "amount": rng.uniform(1, 10_000, n),
            "oldbalanceOrg": rng.uniform(0, 10_000, n),
            "oldbalanceDest": rng.uniform(0, 10_000, n),
            "hour": rng.integers(0, 24, n),
            "is_transfer": rng.integers(0, 2, n),
        }
    )
    df = ft.add_bank_features(df)
    y = (df["drain_ratio"] > 0.9).astype(int)
    model = LGBMClassifier(n_estimators=20, min_child_samples=5, verbose=-1).fit(df[FEATURES], y)
    return {"model": model, "features": FEATURES, "threshold": 0.5, "name": "Test model"}


# ---------- Features ----------


def test_drain_ratio_is_amount_over_balance():
    out = ft.add_bank_features(pd.DataFrame([make_tx(amount=250.0, oldbalanceOrg=1_000.0)]))
    assert out.loc[0, "drain_ratio"] == pytest.approx(0.25)


def test_drain_ratio_is_minus_one_for_zero_balance():
    out = ft.add_bank_features(pd.DataFrame([make_tx(oldbalanceOrg=0.0)]))
    assert out.loc[0, "drain_ratio"] == -1


def test_add_bank_features_does_not_change_the_input():
    df = pd.DataFrame([make_tx()])
    ft.add_bank_features(df)
    assert "drain_ratio" not in df.columns


def test_signed_log1p_keeps_the_sign():
    assert ft.signed_log1p(np.array([-9.0, 0.0, 9.0])).tolist() == pytest.approx(
        [-np.log(10), 0.0, np.log(10)]
    )


# ---------- Thresholds ----------


def test_best_f1_threshold_separates_perfect_scores():
    y = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert 0.3 < ft.best_f1_threshold(y, scores) <= 0.8


def test_check_collapse_flags_constant_scores():
    y = np.array([0] * 95 + [1] * 5)
    assert ft.check_collapse(y, np.full(100, 0.5))["collapsed"]


def test_check_collapse_accepts_good_scores():
    y = np.array([0] * 95 + [1] * 5)
    scores = np.r_[np.linspace(0, 0.4, 95), np.linspace(0.6, 1, 5)]
    assert not ft.check_collapse(y, scores)["collapsed"]


# ---------- Scoring and explanations ----------


def test_reason_text_for_an_emptied_account():
    assert "entire balance" in ft.reason_text("drain_ratio", 1.0)


def test_score_transaction_returns_a_decision(main_model):
    result = ft.score_transaction(make_tx(amount=1_000.0), main_model)
    assert 0 <= result["score"] <= 1
    assert result["decision"] in {"REVIEW", "PASS"}


def test_explain_transaction_gives_reasons(main_model):
    result = ft.explain_transaction(make_tx(amount=1_000.0), main_model)
    reasons = result["reasons_up"] + result["reasons_down"]
    assert reasons
    assert {r["feature"] for r in reasons} <= set(FEATURES)


def test_load_main_model_reads_the_saved_files(main_model, tmp_path):
    joblib.dump(main_model["model"], tmp_path / "ps_main_model.joblib")
    info = {k: v for k, v in main_model.items() if k != "model"}
    (tmp_path / "ps_main_model.json").write_text(json.dumps(info), encoding="utf-8")

    loaded = ft.load_main_model(models_dir=tmp_path, reports_dir=tmp_path)

    assert loaded["threshold"] == 0.5
    assert hasattr(loaded["model"], "predict_proba")


# ---------- GenAI guardrail ----------


FACTS = {"decision": "REVIEW", "score": 0.9731, "amount": 181.0}


def test_guardrail_accepts_numbers_from_the_facts():
    text = "REVIEW: score 0.9731 for an amount of 181."
    assert ft.check_grounding(text, FACTS, draft=text)["ok"]


def test_guardrail_rejects_an_invented_number():
    text = "REVIEW: score 0.9731 for an amount of 5,000."
    result = ft.check_grounding(text, FACTS, draft="REVIEW: score 0.9731 for an amount of 181.")
    assert not result["ok"]
    assert any("5,000" in p for p in result["problems"])


def test_write_explanation_without_llm_uses_the_template(main_model):
    tx = make_tx(amount=1_000.0)
    facts = ft.alert_facts(tx, ft.explain_transaction(tx, main_model))
    result = ft.write_explanation("alert", facts, generator=None)
    assert result["source"] == "template"
    assert facts["decision"] in result["text"]
