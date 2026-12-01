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
| `POST /predict/batch` | Score a list of transactions (used by the replay demo, task 4.5) |
| `GET /health` | Check that the API is up and which model is loaded |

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
| `fraud_probability` | Model score between 0 and 1 |
| `is_fraud` | `true` if `fraud_probability` ≥ the decision threshold |
| `threshold` | The decision threshold used (from the config; 0.5 until task 3.4 sets the cost-based value) |
| `model` | Name of the loaded model, e.g. `paysim_xgboost` |

## How the model is used

The saved model (`models/paysim_xgboost.joblib`) is the full scikit-learn pipeline, including log-scaling, standard scaling and one-hot encoding of `type`. The API turns the request into a one-row table and calls `predict_proba`, so no preprocessing code is duplicated in the API.

The model file and the threshold are read from the config, so the final model selected in task 3.5 and the threshold from task 3.4 can be swapped in without code changes.

## Out of scope

- Credit card dataset inputs (benchmark only).
- Live integration with a real bank or payment system; the API is a functional demonstration.
- Authentication and user accounts.

## Known caveat

PaySim's balance columns may make fraud unusually easy to detect, because of how the simulator updates balances in fraud cases. They are kept because the model needs them, and this is stated as a limitation in the report.

## Latency target

p95 ≤ 200 ms per single-transaction request (Action Plan). Measured with `uv run python -m fraud_detection.latency --dataset paysim`.
