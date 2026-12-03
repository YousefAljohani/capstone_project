"""Short, safe explanations for flagged transactions.

The facts are worked out in code from the transaction and the score. An LLM may only
rephrase those facts. If the LLM is unavailable, or its text contains a number that is
not in the facts, a fixed template is used instead, so /predict never fails because of
the explanation and the text never contains an invented figure.
"""

import json
import os
import re
import urllib.error
import urllib.request

from fraud_detection.nvidia_api import load_api_key

LLM_URL = os.getenv(
    "LLM_API_URL",
    "https://integrate.api.nvidia.com/v1/chat/completions",
)
LLM_MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-bolt-e4b")
LLM_TIMEOUT = 20

# In PaySim, fraud only happens in these two transaction types.
FRAUD_TYPES = {"TRANSFER", "CASH_OUT"}

SYSTEM_PROMPT = (
    "You write a short note for a bank fraud analyst. "
    "Use ONLY the facts provided. Do not add reasons, causes, names or numbers "
    "that are not in the facts. Do not say the transaction is definitely fraud; "
    "say it was flagged for review. Write 2 or 3 plain sentences, no lists. "
    "Copy numbers exactly as given."
)

NUMBER_PATTERN = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def build_facts(transaction: dict, fraud_probability: float, threshold: float) -> list[str]:
    """Facts about the transaction, each one computed from the numbers (no guessing)."""

    kind = str(transaction["type"])
    amount = float(transaction["amount"])
    old_orig = float(transaction["oldbalanceOrg"])
    new_orig = float(transaction["newbalanceOrig"])
    old_dest = float(transaction["oldbalanceDest"])
    new_dest = float(transaction["newbalanceDest"])

    facts = [
        f"The model gave a fraud probability of {fraud_probability * 100:.1f}%, "
        f"above the alert threshold of {threshold * 100:.1f}%.",
        f"Transaction type: {kind}, amount: {amount:,.2f}.",
    ]

    if kind in FRAUD_TYPES:
        facts.append(f"{kind} is one of the two types where fraud occurs in the PaySim data.")

    if old_orig > 0 and new_orig == 0 and amount >= old_orig:
        facts.append(
            f"The sender's balance went from {old_orig:,.2f} to {new_orig:,.2f}, "
            "so the whole balance was moved."
        )

    if old_dest == 0 and kind in FRAUD_TYPES:
        facts.append("The receiving account had a balance of 0 before the transaction.")

    if kind in FRAUD_TYPES and amount > 0 and new_dest == old_dest:
        facts.append(
            f"The receiving account's balance did not change (it stayed at {new_dest:,.2f})."
        )

    if kind != "CASH_IN" and abs(old_orig - amount - new_orig) > 0.01:
        facts.append("The sender's balance change does not match the amount sent.")

    return facts


def template_explanation(facts: list[str]) -> str:
    """Fixed wording built only from the facts. Used when the LLM is not available."""

    return "Flagged for analyst review. " + " ".join(facts)


def numbers_in(text: str) -> set[float]:
    return {float(match.replace(",", "")) for match in NUMBER_PATTERN.findall(text)}


def is_grounded(text: str, facts: list[str]) -> bool:
    """True if every number in the text also appears in the facts."""

    return numbers_in(text) <= numbers_in(" ".join(facts))


def llm_explanation(facts: list[str]) -> str:
    """Ask the LLM to rephrase the facts. Raises on any failure."""

    body = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Facts:\n" + "\n".join(f"- {fact}" for fact in facts)},
        ],
        "temperature": 0,
        "max_tokens": 160,
    }

    request = urllib.request.Request(
        LLM_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {load_api_key()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=LLM_TIMEOUT) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"LLM API returned HTTP {error.code} for {LLM_MODEL}: {details}"
        ) from error

    text = data["choices"][0]["message"]["content"].strip()

    if not text:
        raise RuntimeError("The LLM returned an empty explanation.")

    return text


def explain_transaction(transaction: dict, fraud_probability: float, threshold: float) -> dict:
    """Return {"explanation": text, "explanation_source": "llm" or "template"}.

    Never raises: any LLM problem falls back to the template.
    """

    facts = build_facts(transaction, fraud_probability, threshold)

    try:
        text = llm_explanation(facts)

        if is_grounded(text, facts):
            return {"explanation": text, "explanation_source": "llm"}

    except (RuntimeError, KeyError, IndexError, TypeError, ValueError, OSError):
        pass

    return {
        "explanation": template_explanation(facts),
        "explanation_source": "template",
    }
