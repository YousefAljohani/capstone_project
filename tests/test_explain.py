"""Tests for the explanation layer, with a fake LLM (no network, no API key)."""

import pytest

from fraud_detection import explain

FLAGGED = {
    "step": 1,
    "type": "TRANSFER",
    "amount": 181.0,
    "oldbalanceOrg": 181.0,
    "newbalanceOrig": 0.0,
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0,
}

NORMAL = {
    "step": 1,
    "type": "PAYMENT",
    "amount": 50.0,
    "oldbalanceOrg": 500.0,
    "newbalanceOrig": 450.0,
    "oldbalanceDest": 1000.0,
    "newbalanceDest": 1000.0,
}


def facts_text(transaction, probability=0.95, threshold=0.892):
    return " ".join(explain.build_facts(transaction, probability, threshold))


def test_facts_describe_an_emptied_account():
    text = facts_text(FLAGGED)

    assert "95.0%" in text
    assert "89.2%" in text
    assert "whole balance was moved" in text
    assert "balance of 0 before" in text
    assert "did not change" in text


def test_facts_for_an_ordinary_payment_have_no_warning_signals():
    text = facts_text(NORMAL)

    assert "whole balance" not in text
    assert "does not match" not in text
    assert "two types where fraud occurs" not in text


def test_facts_flag_a_balance_that_does_not_add_up():
    transaction = {**NORMAL, "type": "CASH_OUT", "newbalanceOrig": 100.0}

    assert "does not match the amount" in facts_text(transaction)


def test_grounded_text_passes_and_invented_numbers_fail():
    facts = explain.build_facts(FLAGGED, 0.95, 0.892)

    assert explain.is_grounded("The sender's balance went from 181.00 to 0.00.", facts)
    assert not explain.is_grounded("The sender moved 999.00 in total.", facts)


def test_llm_text_is_used_when_it_only_repeats_the_facts(monkeypatch):
    monkeypatch.setattr(
        explain,
        "llm_explanation",
        lambda facts: "Flagged for review: the sender moved 181.00 and was left with 0.00.",
    )

    result = explain.explain_transaction(FLAGGED, 0.95, 0.892)

    assert result["explanation_source"] == "llm"
    assert "181.00" in result["explanation"]


def test_template_is_used_when_the_llm_invents_a_number(monkeypatch):
    monkeypatch.setattr(
        explain, "llm_explanation", lambda facts: "The sender lost 12345.00 in this transfer."
    )

    result = explain.explain_transaction(FLAGGED, 0.95, 0.892)

    assert result["explanation_source"] == "template"
    assert "12345" not in result["explanation"]


@pytest.mark.parametrize("error", [RuntimeError("no key"), OSError("offline"), KeyError("choices")])
def test_template_is_used_when_the_llm_fails(monkeypatch, error):
    def fail(facts):
        raise error

    monkeypatch.setattr(explain, "llm_explanation", fail)

    result = explain.explain_transaction(FLAGGED, 0.95, 0.892)

    assert result["explanation_source"] == "template"
    assert result["explanation"].startswith("Flagged for analyst review.")


def test_llm_request_carries_the_facts_and_a_grounding_prompt(monkeypatch):
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"choices": [{"message": {"content": "Flagged for review."}}]}'

    def fake_urlopen(request, timeout):
        captured["body"] = request.data.decode("utf-8")
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setattr(explain.urllib.request, "urlopen", fake_urlopen)

    text = explain.llm_explanation(explain.build_facts(FLAGGED, 0.95, 0.892))

    assert text == "Flagged for review."
    assert "Use ONLY the facts provided" in captured["body"]
    assert "181.00" in captured["body"]
    assert captured["timeout"] == explain.LLM_TIMEOUT
