# Model Card — LightGBM (PaySim main model)

*Real-Time Fraud Detection with Self-Monitoring — Proof of Concept · version 03c · 2026-11-30 · owner: Fraud analytics team (PoC)*

## 1. Model details

| Item | Value |
|---|---|
| Algorithm | LightGBM (gradient-boosted trees) |
| Inputs | amount, oldbalanceOrg, oldbalanceDest, hour, is_transfer, drain_ratio |
| Derived input | `drain_ratio` = amount ÷ sender balance before the transaction (−1 when the balance is 0) |
| Output | Fraud score 0–1; **REVIEW** when score ≥ 0.5862, else **PASS** |
| Training data | PaySim days 1–12 (TRANSFER and CASH_OUT only) |
| Threshold rule | Maximum F1 on the validation days (13–14); never tuned on test or monitoring days |
| Chosen by | `03c-train-paysim` (default settings, CPU) |
| Speed | Model alone p99 0.84 ms; score + explanation p99 5.7 ms (CPU) |
| Files | `models/ps_main_model.joblib`, `reports/ps_main_model.json`, shared code `src/fraud_detection/toolkit.py` |

## 2. Intended use

- Score each mobile-money TRANSFER / CASH_OUT **before it is executed** and send high-risk ones to a fraud analyst, with the reasons.
- A decision-support tool: the analyst decides; the model never blocks a customer on its own.
- **Out of scope:** other transaction types, card payments, credit decisions, any use on customers or channels the model was not trained on, and any use without the monitoring of section 6.

## 3. Data

- **PaySim** — a public, *synthetic* mobile-money simulation (30 days used; day 31 excluded because it contains only fraud). Results must be confirmed on the bank's own data.
- Split by time: train days 1–12, validation 13–14, test 15–17, monitoring 18–30. Rows (fraud): train 1,729,766 (3,279), val 361,181 (488), test 524,875 (822), monitor 154,315 (3,352).
- Only information a bank has **before** the transaction is used. The balance-error columns and the balances *after* the transaction were removed (simulation artifacts / not available in time).
- No personal or demographic data is present, so fairness across customer groups cannot be measured here.

## 4. Evaluation (test days, never used for any choice)

| Metric | Value |
|---|---|
| PR-AUC (95% bootstrap interval) | 0.9914 (0.988–0.995) |
| Recall — share of fraud cases caught | 94.4% |
| Precision — share of alerts that are fraud | 95.4% |
| Money caught — share of fraud amount stopped | 99.5% |
| Alerts / false alarms / missed fraud per day | 271 / 12.3 / 15.3 |

## 5. Explainability

- Every alert carries its top reasons from **exact TreeSHAP** (base value + contributions = model output, checked).
- Main drivers for fraud: `drain_ratio` 65.2%; `oldbalanceDest` 9.9%; `oldbalanceOrg` 9.1%; `amount` 7.1%.
- Day-to-day stability of the explanations: at most 2.6 points of change across the test days.
- Plain-language text from fixed templates; an optional **local** LLM may reword it, and every number it writes is checked against the facts (backend in the last run: ollama (granite4.1:8b); guardrail test (12 cases) passed). In the last run the check rejected 55% of the LLM texts, which then fell back to the template.

## 6. Monitoring and retraining

- Daily: data checks (volume, unit/currency), drift (alert rate, PSI, explanation share), and performance on labelled days (labels assumed 3 days late).
- Retraining only when labelled performance drops; never on days flagged as data incidents; a new model must not collapse **and** must beat the current one on the latest labelled days; deployment needs human approval.
- Simulated on days 18–30 (fraud caught, number of models used in brackets):

| Scenario | Static | Periodic | Drift-triggered |
|---|---|---|---|
| Real days | 95.0% (1) | 95.3% (5) | 95.0% (1) |
| Partial drain | 21.5% (1) | 55.6% (5) | 54.2% (3) |
| Currency error | 95.0% (1) | 95.3% (5) | 95.0% (1) |
| Data outage | 95.1% (1) | 95.1% (5) | 95.1% (1) |

## 7. Limitations and risks

- **Synthetic data.** PaySim has artifacts: legitimate amounts larger than the balance, almost no legitimate night activity, empty days. Part of what the model learned (for example *amount > balance = legitimate*) would not hold in a real bank.
- **Single-signal dependency.** `drain_ratio` carries 65.2% of the explanation. Fraudsters who stop emptying accounts weaken the model; this is monitored (explanation share) and tested (partial-drain scenario).
- **Prior shift.** After day 17 the volume of legitimate transactions collapses while fraud continues; alert rates rise sharply. The monitoring treats this as a data change, not as a reason to retrain.
- **Few signals.** No customer history, device, location or beneficiary information — the main levers a real deployment would add.
- **Threshold.** Chosen by maximum F1; a bank should set it from analyst capacity (alerts per day) and the cost of a missed fraud.

## 8. Governance

- Owner: Fraud analytics team (PoC). Every model version is saved with its description (`reports/ps_main_model.json`).
- Changes to the model require: a failed performance check, a challenger that passes the gate, and sign-off by the model risk owner.
- All documents in this folder are regenerated from the results by `07-report-model-card.ipynb`.
