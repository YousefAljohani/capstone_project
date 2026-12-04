# API Input Scope (WBS 4.1)

**Decision:** the fraud detection API accepts **PaySim transactions in dataset format**. The credit card dataset is not served by the API; it is kept as a benchmark in the report.

## Why PaySim

- The credit card features V1–V28 are anonymized PCA outputs. They cannot be produced from real bank data, so a credit card API could only ever accept rows copied from the dataset (instructor review, comment 3).
- PaySim has readable fields (transaction type, amount, account balances), which makes the live demo easy to follow.
- The team agreed on PaySim for the demo in the mentoring session.

## Endpoints

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Score one transaction |

The API has a single endpoint. `/health` and `/predict/batch` were considered but are not built; the live demo replays transactions one at a time through `/predict`.

## Input fields

These are the 7 columns the PaySim model was trained on (`feature_columns` in `src/fraud_detection/features.py`).

| Field | Type | Rule |
|---|---|---|
| `step` | integer | 1–744 (hour of the 31-day simulation) |
| `type` | text | one of `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER` |
| `amount` | number | ≥ 0 |
| `oldbalanceOrg` | number | ≥ 0 |
| `newbalanceOrig` | number | ≥ 0 |
| `oldbalanceDest` | number | ≥ 0 |
| `newbalanceDest` | number | ≥ 0 |

- **Accepted but ignored:** `nameOrig`, `nameDest`, `isFlaggedFraud`. The model drops them (account IDs and the simulator's own rule flag), but accepting them lets a raw CSV row be sent unchanged during the replay.
- **Rejected:** `isFraud`. It is the label. The replay script keeps it on its own side to show whether each alert was correct.
- Requests with missing fields or values outside the rules above return a validation error (HTTP 422).

Example request:

```json
{
  "step": 1,
  "type": "TRANSFER",
  "amount": 181.0,
  "oldbalanceOrg": 181.0,
  "newbalanceOrig": 0.0,
  "oldbalanceDest": 0.0,
  "newbalanceDest": 0.0
}
```

## Output

| Field | Meaning |
|---|---|
| `transaction` | The transaction that was scored, as received |
| `fraud_probability` | Model score between 0 and 1 |
| `is_fraud` | `true` if `fraud_probability` ≥ the decision threshold |
| `alert` | `ALERT` if `is_fraud`, otherwise `NO_ALERT` |
| `threshold` | The decision threshold used (0.892, fixed in the code; chosen in task 3.4) |
| `model` | Name of the model that scored the transaction (`nvidia-kumo-tabular`) |
| `explanation` | Short note for the analyst on why the transaction was flagged; `null` when there is no alert |
| `explanation_source` | `llm` or `template`; `null` when there is no alert |

## How the model is used

The demo API uses NVIDIA's hosted Kumo Tabular endpoint (`POST https://ai.api.nvidia.com/v1/structured-data/nvidia/kumo-tabular/predictions`). Kumo is a tabular foundation model that learns in context, so nothing is trained or saved locally. For each request the API sends a small context of labeled PaySim rows (fraud and non-fraud) together with the new transaction, and Kumo returns the fraud probability for it.

The API key is read from the `NVIDIA_API_KEY` environment variable (a local, git-ignored `.env` file; see `.env.example`).

The decision threshold (0.892) is set in `src/fraud_detection/nvidia_api.py`. It was chosen on a validation split by best F1 (`scripts/kumo_threshold.py`, result in `reports/results/paysim_kumo_api_threshold.json`).

## Explanations for flagged transactions

Only transactions that raise an alert get an explanation (`src/fraud_detection/explain.py`):

1. **Facts first.** Code computes the facts from the transaction and the score: the score and the threshold, the type and amount, whether the sender's whole balance was moved, whether the receiving account was empty or unchanged, and whether the sender's balance change matches the amount.
2. **LLM rephrases.** An LLM (NVIDIA's hosted chat endpoint, the same `NVIDIA_API_KEY`; model set by `LLM_MODEL`) turns those facts into 2–3 sentences. It is told to use only the facts, add no reasons, and not call the transaction definitely fraud.
3. **Check, then fallback.** Every number in the LLM text must appear in the facts. If it does not, or the LLM is unavailable or slow (20 s timeout), a fixed template built from the same facts is returned instead. A failure here never makes `/predict` fail.
4. **Human review.** The text is a draft for the analyst. The Streamlit app labels it as such and shows whether it was AI-written or template-based.

The explanation does not use SHAP or model internals, and it states no cause that is not in the input.

## Out of scope

- Credit card dataset inputs (benchmark only).
- Live integration with a real bank or payment system; the API is a functional demonstration.
- Authentication and user accounts.

## Known caveat

PaySim's balance columns may make fraud unusually easy to detect, because of how the simulator updates balances in fraud cases. They are kept because the model needs them, and this is stated as a limitation in the report.

## Latency target

p95 ≤ 200 ms per single-transaction request (Action Plan). Kumo through the hosted endpoint is slower than this in local tests (about 388 ms p50), so this trade-off is documented in task 3.5. Measured with `uv run python -m fraud_detection.latency --dataset paysim`. For flagged transactions the LLM explanation adds its own call (a second or two when the LLM answers; the template fallback is instant).
