# Executive Summary — Real-Time Fraud Detection with Self-Monitoring — Proof of Concept

*2026-11-30*

## The problem

Fraud must be stopped **before** money leaves the account, but alerts cost analyst time and every model ages as fraud changes. Banks need a system that is fast, explains itself, and knows when it needs attention.

## What we built

1. **Real-time scoring** of each transfer / cash-out, with the reasons for every alert.
2. **Daily self-monitoring** that separates data problems from real model decay and retrains only when it helps — with human approval.
3. **Plain-language explanations** produced locally; a language model may only reword verified facts.
4. A **scenario simulator** and a demo app that show all of this working.

## Results (public PaySim data, test days the model never saw)

- **94.4% of fraud cases caught**, **99.5% of the fraud amount stopped**; **95.4% of alerts are real fraud** (about 271 alerts and 12.3 false alarms per day).
- **Decision + reasons in 5.7 ms** (p99, ordinary CPU).
- **Self-monitoring:** on the real days 18–30 the system detected the large shift in the data and kept the model (fraud caught 95.0%), while blind retraining every 3 days used 5 models (fraud caught 95.3%).
- **When fraudsters adapt** (partial-drain scenario): fraud caught 21.5% without retraining, 55.6% with blind retraining every 3 days, **54.2% with our rules**: about the same as blind retraining, with 3 models instead of 5. No strategy recovers fully, because the main signal (an emptied account) is gone; customer history is the fix.
- **Data incidents** (currency error, missing data) are detected the same day and never used for retraining.

## What it means for the bank

- A manageable alert queue (about 271 a day, 95% of them real fraud), each alert with reasons an analyst can check in seconds.
- A model that reports its own health daily, instead of failing silently.
- Explanations and retraining decisions that are auditable: every number traces back to a saved result.

## Limits

- The data is synthetic; absolute numbers will be different on real transactions.
- The model relies heavily on one behaviour (emptying the account); this is monitored, and customer history would reduce it.
- The small local language model adds little so far: the check rejected 55% of its texts, and the fixed templates were shown instead. The templates alone are enough for the analyst.

## Proposed next step

A **pilot on 2–3 months of the bank's own anonymised transfers**, running in shadow mode (no customer impact): the same pipeline, the bank's threshold set by analyst capacity, and a weekly review of alerts and monitoring notes with the fraud team.
