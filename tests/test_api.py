"""Tests for the fraud detection API (POST /predict) with a fake NVIDIA call.

No network, no API key and no real PaySim file are needed: the call to NVIDIA Kumo
is replaced by a fake, and the context data is a tiny made-up table.
"""

import urllib.error

import pandas as pd
import pytest
from pydantic import ValidationError

from fraud_detection import api, nvidia_api
from fraud_detection.api import Transaction

VALID_TRANSACTION = {
    "step": 1,
    "type": "TRANSFER",
    "amount": 181.0,
    "oldbalanceOrg": 181.0,
    "newbalanceOrig": 0.0,
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0,
}


def fake_response(probability):
    """What NVIDIA returns for one query row."""
    return {"predictions": [{"probabilities": {"0": 1 - probability, "1": probability}}]}


@pytest.fixture
def tiny_context() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "step": [1, 2, 3],
            "type": ["PAYMENT", "TRANSFER", "CASH_OUT"],
            "amount": [10.0, 20.0, 30.0],
            "oldbalanceOrg": [100.0, 200.0, 300.0],
            "newbalanceOrig": [90.0, 180.0, 270.0],
            "oldbalanceDest": [0.0, 0.0, 0.0],
            "newbalanceDest": [10.0, 20.0, 30.0],
            "isFraud": [0, 1, 0],
        }
    )


# ---------- input validation ----------


def test_valid_transaction_is_accepted():
    assert Transaction(**VALID_TRANSACTION).type == "TRANSFER"


@pytest.mark.parametrize("step", [0, 745])
def test_step_outside_range_is_rejected(step):
    with pytest.raises(ValidationError):
        Transaction(**{**VALID_TRANSACTION, "step": step})


@pytest.mark.parametrize(
    "field", ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
)
def test_negative_amounts_and_balances_are_rejected(field):
    with pytest.raises(ValidationError):
        Transaction(**{**VALID_TRANSACTION, field: -1.0})


def test_missing_field_is_rejected():
    data = dict(VALID_TRANSACTION)
    del data["amount"]
    with pytest.raises(ValidationError):
        Transaction(**data)


# ---------- request sent to NVIDIA ----------


def test_build_payload_has_one_query_row(tiny_context):
    payload = nvidia_api.build_payload(tiny_context, VALID_TRANSACTION)

    rows = payload["predict"]["instance_table"]["rows"]
    assert len(rows) == 1
    assert rows[0][1:] == [1, "TRANSFER", 181.0, 181.0, 0.0, 0.0, 0.0]


def test_build_payload_context_rows_carry_the_label(tiny_context):
    payload = nvidia_api.build_payload(tiny_context, VALID_TRANSACTION)

    context = payload["context"]["instance_table"]
    assert context["columns"] == ["row_id", *nvidia_api.FEATURES, "isFraud"]
    assert [row[-1] for row in context["rows"]] == ["0", "1", "0"]
    assert payload["predict"]["instance_table"]["columns"] == ["row_id", *nvidia_api.FEATURES]


# ---------- decision rule ----------


def test_probability_above_threshold_raises_alert(monkeypatch, tiny_context):
    monkeypatch.setattr(nvidia_api, "call_kumo_api", lambda payload: fake_response(0.95))

    result = nvidia_api.predict_transaction(VALID_TRANSACTION, tiny_context)

    assert result["is_fraud"] is True
    assert result["alert"] == "ALERT"
    assert result["threshold"] == 0.892
    assert result["model"] == "nvidia-kumo-tabular"


def test_probability_below_threshold_is_not_an_alert(monkeypatch, tiny_context):
    monkeypatch.setattr(nvidia_api, "call_kumo_api", lambda payload: fake_response(0.10))

    result = nvidia_api.predict_transaction(VALID_TRANSACTION, tiny_context)

    assert result["is_fraud"] is False
    assert result["alert"] == "NO_ALERT"


def test_probability_exactly_at_threshold_raises_alert(monkeypatch, tiny_context):
    monkeypatch.setattr(
        nvidia_api, "call_kumo_api", lambda payload: fake_response(nvidia_api.THRESHOLD)
    )

    assert nvidia_api.predict_transaction(VALID_TRANSACTION, tiny_context)["is_fraud"] is True


@pytest.mark.parametrize("bad_response", [{}, {"predictions": []}, {"predictions": [{}]}])
def test_bad_nvidia_response_raises(monkeypatch, tiny_context, bad_response):
    monkeypatch.setattr(nvidia_api, "call_kumo_api", lambda payload: bad_response)

    with pytest.raises(RuntimeError):
        nvidia_api.predict_transaction(VALID_TRANSACTION, tiny_context)


# ---------- the endpoint function ----------


def test_predict_endpoint_returns_the_documented_fields(monkeypatch, tiny_context):
    monkeypatch.setattr(api, "get_context", lambda: tiny_context)
    monkeypatch.setattr(nvidia_api, "call_kumo_api", lambda payload: fake_response(0.95))
    monkeypatch.setattr(
        api,
        "explain_transaction",
        lambda transaction, probability, threshold: {
            "explanation": "Flagged for analyst review.",
            "explanation_source": "template",
        },
    )

    response = api.predict(Transaction(**VALID_TRANSACTION))

    assert set(response) == {
        "transaction",
        "fraud_probability",
        "is_fraud",
        "alert",
        "threshold",
        "model",
        "explanation",
        "explanation_source",
    }
    assert response["transaction"] == VALID_TRANSACTION
    assert response["fraud_probability"] == pytest.approx(0.95)
    assert response["alert"] == "ALERT"
    assert response["explanation"] == "Flagged for analyst review."
    assert response["explanation_source"] == "template"


def test_legitimate_transaction_gets_no_explanation(monkeypatch, tiny_context):
    monkeypatch.setattr(api, "get_context", lambda: tiny_context)
    monkeypatch.setattr(nvidia_api, "call_kumo_api", lambda payload: fake_response(0.05))

    def must_not_be_called(*args):
        raise AssertionError("explanations are only written for flagged transactions")

    monkeypatch.setattr(api, "explain_transaction", must_not_be_called)

    response = api.predict(Transaction(**VALID_TRANSACTION))

    assert response["alert"] == "NO_ALERT"
    assert response["explanation"] is None
    assert response["explanation_source"] is None


def test_predict_route_is_registered():
    paths = {route.path: route.methods for route in api.app.routes if hasattr(route, "methods")}
    assert "POST" in paths["/predict"]


# ---------- API key and NVIDIA errors ----------


def test_api_key_must_start_with_nvapi(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "not-a-real-key")

    with pytest.raises(RuntimeError):
        nvidia_api.load_api_key()


def test_valid_api_key_is_returned(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")

    assert nvidia_api.load_api_key() == "nvapi-test"


def test_http_error_is_reported_as_runtime_error(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")

    def fail(request, timeout):
        raise urllib.error.URLError("no connection")

    monkeypatch.setattr(nvidia_api.urllib.request, "urlopen", fail)

    with pytest.raises(RuntimeError, match="Could not connect"):
        nvidia_api.call_kumo_api({})


# ---------- context sampling ----------


def test_load_context_samples_the_requested_rows(monkeypatch, tmp_path):
    rows = [(1, "PAYMENT", 5.0, 50.0, 45.0, 0.0, 5.0, 0)] * 30
    rows += [(2, "TRANSFER", 90.0, 90.0, 0.0, 0.0, 0.0, 1)] * 10
    csv_path = tmp_path / "paysim.csv"
    pd.DataFrame(rows, columns=[*nvidia_api.FEATURES, nvidia_api.TARGET]).to_csv(
        csv_path, index=False
    )
    monkeypatch.setattr(nvidia_api, "CSV_PATH", csv_path)
    monkeypatch.setattr(nvidia_api, "NORMAL_ROWS", 20)
    monkeypatch.setattr(nvidia_api, "FRAUD_ROWS", 5)

    context = nvidia_api.load_context()

    assert len(context) == 25
    assert context[nvidia_api.TARGET].sum() == 5


def test_load_context_fails_without_the_dataset(monkeypatch, tmp_path):
    monkeypatch.setattr(nvidia_api, "CSV_PATH", tmp_path / "missing.csv")

    with pytest.raises(FileNotFoundError):
        nvidia_api.load_context()
