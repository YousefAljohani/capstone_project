"""Shared code for the PaySim system: features, scoring, explanations and alert texts.

Used by the explainability, monitoring, GenAI and model card notebooks and by the
Streamlit app, so every part scores and explains a transaction the same way.
"""

from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud_detection.config import load_config

RAW_COLUMNS = ["amount", "oldbalanceOrg", "oldbalanceDest", "hour", "is_transfer"]

FEATURE_LABELS = {
    "amount": "Amount",
    "oldbalanceOrg": "Sender balance before",
    "newbalanceOrig": "Sender balance after",
    "oldbalanceDest": "Receiver balance before",
    "newbalanceDest": "Receiver balance after",
    "hour": "Hour of day",
    "is_transfer": "Transaction type",
    "drain_ratio": "Share of balance moved",
    "errorBalanceOrig": "Sender balance mismatch",
    "errorBalanceDest": "Receiver balance mismatch",
}


def add_bank_features(df):
    out = df.copy()
    balance = out["oldbalanceOrg"].to_numpy(dtype="float64")
    amount = out["amount"].to_numpy(dtype="float64")
    ratio = np.divide(amount, balance, out=np.full(len(out), -1.0), where=balance > 0)
    out["drain_ratio"] = ratio.astype("float32")
    return out


POST_TRANSACTION_COLUMNS = [
    "newbalanceOrig",
    "newbalanceDest",
    "errorBalanceOrig",
    "errorBalanceDest",
]


def main_model_warning(main):
    used = [c for c in main.get("features", []) if c in POST_TRANSACTION_COLUMNS]
    if used:
        return (
            "⚠️ The main model uses columns a bank does not have at decision time "
            f"({', '.join(used)}). "
            "Re-run 03c-train-paysim (and 03e-train-paysim-tuning if used), then this notebook."
        )
    if main.get("version") not in ("03c", "03e"):
        return (
            "⚠️ The main model was saved by an old notebook version. Re-run "
            "03c-train-paysim (and 03e-train-paysim-tuning if used)."
        )
    return None


def load_main_model(models_dir: str | Path | None = None, reports_dir: str | Path | None = None):
    """Load the main PaySim model and its settings (features, threshold, name).

    The folders default to `models_dir` and `reports_dir` in configs/config.yaml.
    """
    paths = load_config()["paths"]
    models_dir = Path(models_dir or paths["models_dir"])
    reports_dir = Path(reports_dir or paths["reports_dir"])
    with (reports_dir / "ps_main_model.json").open(encoding="utf-8") as f:
        info = json.load(f)
    info["model"] = joblib.load(models_dir / "ps_main_model.joblib")
    return info


def _estimator(model):
    return model.steps[-1][1] if hasattr(model, "steps") else model


def raw_score(model, X):
    est = _estimator(model)
    kind = type(est).__name__
    if kind == "LGBMClassifier":
        return est.predict(X, raw_score=True)
    if kind == "XGBClassifier":
        return est.predict(X, output_margin=True)
    if kind == "CatBoostClassifier":
        return est.predict(X, prediction_type="RawFormulaVal")
    p = np.clip(model.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def contributions(model, X):
    est = _estimator(model)
    kind = type(est).__name__
    if kind == "LGBMClassifier":
        out = est.predict(X, pred_contrib=True)
    elif kind == "XGBClassifier":
        import xgboost as xgb

        out = est.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    elif kind == "CatBoostClassifier":
        from catboost import Pool

        out = est.get_feature_importance(Pool(X), type="ShapValues")
    else:
        import shap

        explanation = shap.Explainer(est, X)(X)
        values = explanation.values
        base = np.broadcast_to(explanation.base_values, (len(X),))
        if values.ndim == 3:
            values, base = values[:, :, 1], np.asarray(explanation.base_values)[:, 1]
        return np.asarray(values), np.asarray(base)
    out = np.asarray(out)
    return out[:, :-1], out[:, -1]


def reason_text(feature, value, lang="en"):
    if feature == "drain_ratio":
        if value < 0:
            return "The sender had a zero balance before the transaction"
        if abs(value - 1) < 1e-6:
            return "The transaction moves the sender's entire balance (account emptied)"
        if abs(value - 1) <= 0.01:
            return (
                f"The transaction moves {value:.1%} of the sender's balance (practically "
                "the whole account)"
            )
        if value > 1:
            return f"The amount is {value:,.1f}× the sender's balance"
        return f"The amount is {value:.0%} of the sender's balance"
    if feature == "is_transfer":
        return "Transaction type: TRANSFER" if value >= 0.5 else "Transaction type: CASH_OUT"
    if feature == "hour":
        return f"Time of day: {int(value):02d}:00"
    if feature == "oldbalanceDest" and value == 0:
        return "The receiving account had a zero balance"
    if feature == "oldbalanceOrg" and value == 0:
        return "The sending account had a zero balance"
    return f"{FEATURE_LABELS.get(feature, feature)}: {value:,.0f}"


def build_reasons(features, values, contribs, top_k=3):
    order = np.argsort(-contribs)
    up = [i for i in order if contribs[i] > 0][:top_k]
    down = [i for i in order[::-1] if contribs[i] < 0][:top_k]

    def make(i):
        return {
            "feature": features[i],
            "value": float(values[i]),
            "contribution": float(contribs[i]),
            "direction": "raises risk" if contribs[i] > 0 else "lowers risk",
            "text": reason_text(features[i], float(values[i])),
        }

    return [make(i) for i in up], [make(i) for i in down]


def score_transaction(tx, main):
    start = time.perf_counter()
    row = add_bank_features(pd.DataFrame([tx]))[main["features"]]
    score = float(main["model"].predict_proba(row)[0, 1])
    return {
        "score": round(score, 4),
        "decision": "REVIEW" if score >= main["threshold"] else "PASS",
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
    }


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def shapley_contributions(proba_fn, row, background, eps=1e-6):
    import itertools
    import math

    cols = list(row.columns)
    n = len(cols)
    x = row.iloc[0].to_numpy(dtype="float64")
    B = background[cols].to_numpy(dtype="float64")
    masks = np.array(list(itertools.product([False, True], repeat=n)))
    data = np.where(masks[:, None, :], x[None, None, :], B[None, :, :]).reshape(-1, n)
    p = np.clip(
        np.asarray(proba_fn(pd.DataFrame(data, columns=cols)), dtype="float64"), eps, 1 - eps
    )
    v = np.log(p / (1 - p)).reshape(len(masks), len(B)).mean(axis=1)
    index = {tuple(m): k for k, m in enumerate(masks)}
    phi = np.zeros(n)
    for k, m in enumerate(masks):
        size = int(m.sum())
        weight = (
            math.factorial(size) * math.factorial(n - size - 1) / math.factorial(n)
            if size < n
            else 0.0
        )
        for i in np.where(~m)[0]:
            with_i = m.copy()
            with_i[i] = True
            phi[i] += weight * (v[index[tuple(with_i)]] - v[k])
    return phi[None, :], np.array([v[0]])


def explain_transaction(tx, main, top_k=3):
    start = time.perf_counter()
    row = add_bank_features(pd.DataFrame([tx]))[main["features"]]
    if main.get("proba_fn") is not None:
        score = float(main["proba_fn"](row)[0])
        contribs, base = shapley_contributions(main["proba_fn"], row, main["background"])
    else:
        score = float(main["model"].predict_proba(row)[0, 1])
        contribs, base = contributions(main["model"], row)
    up, down = build_reasons(
        main["features"], row.iloc[0].to_numpy(dtype="float64"), contribs[0], top_k
    )
    return {
        "score": round(score, 4),
        "decision": "REVIEW" if score >= main["threshold"] else "PASS",
        "threshold": round(float(main["threshold"]), 4),
        "model": main["name"],
        "base_value": float(base[0]),
        "reasons_up": up,
        "reasons_down": down,
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
    }


def best_f1_threshold(y_true, scores):
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return float(thresholds[np.nanargmax(f1[:-1])])


def check_collapse(y_true, scores):
    from sklearn.metrics import average_precision_score

    ap = average_precision_score(y_true, scores)
    distinct = len(np.unique(np.round(scores, 6)))
    return {
        "PR-AUC": float(ap),
        "distinct scores": int(distinct),
        "collapsed": bool(ap < min(3 * np.mean(y_true), 0.5) or distinct <= 2),
    }


ACTIONS = {
    "en": {
        "REVIEW": "Hold the transaction for an analyst and confirm it with the customer before "
        "release.",
        "PASS": "No action: the transaction is processed normally.",
    },
}


def alert_facts(tx, explanation):
    row = add_bank_features(pd.DataFrame([tx])).iloc[0]

    def clean(r):
        return {"feature": r["feature"], "value": round(r["value"], 4), "text": r["text"]}

    return {
        "decision": explanation["decision"],
        "score": round(explanation["score"], 4),
        "threshold": explanation["threshold"],
        "model": explanation["model"],
        "amount": round(float(row["amount"]), 2),
        "type": "TRANSFER" if row["is_transfer"] >= 0.5 else "CASH_OUT",
        "hour": int(row["hour"]),
        "sender_balance_before": round(float(row["oldbalanceOrg"]), 2),
        "receiver_balance_before": round(float(row["oldbalanceDest"]), 2),
        "share_of_balance_moved": None
        if row["drain_ratio"] < 0
        else round(float(row["drain_ratio"]), 4),
        "reasons_raising_risk": [clean(r) for r in explanation["reasons_up"]],
        "reasons_lowering_risk": [clean(r) for r in explanation["reasons_down"]],
    }


def alert_parts(facts, lang="en"):
    up = [r["text"] for r in facts["reasons_raising_risk"]]
    down = [r["text"] for r in facts["reasons_lowering_risk"]]
    d = facts["decision"]
    head = f"**{d}** — risk score {facts['score']:.4f} (review threshold {facts['threshold']:.4f})."
    body = ["What raised the risk most:" if up else "No factor clearly raised the risk."] + [
        f"- {t}" for t in up
    ]
    if down:
        body += ["", "What lowered the risk:"] + [f"- {t}" for t in down]
    foot = f"Next step: {ACTIONS['en'][d]}"
    return head, "\n".join(body), foot


def _join(head, body, foot):
    return "\n\n".join(p for p in [head, body, foot] if p)


def alert_template(facts, lang="en"):
    return _join(*alert_parts(facts, lang))


DECISION_HEADLINES = {
    "en": {
        "OK": "all monitoring signals are within their limits. No action needed.",
        "WATCH": "the data has shifted, but the model still performs well on the days whose "
        "labels have arrived. No retraining; keep watching.",
        "DATA CHECK": "the incoming data looks wrong or incomplete. Retraining is blocked and "
        "the day is excluded from training until the data team confirms the feed.",
        "NEW BASELINE": "the lower volume has lasted several days, so it is accepted as the "
        "new normal.",
        "PERFORMANCE DROP": "the model is catching less fraud on the days whose labels have "
        "arrived.",
        "RETRAIN REJECTED": "performance dropped and a new model was trained, but it did not "
        "beat the current one, so the current model stays.",
        "RETRAINED": "performance dropped and the new model beat the current one. It is "
        "recommended for deployment from tomorrow, subject to approval by the "
        "model risk owner.",
    },
}

DROP_NEXT_STEP = {
    "en": {
        "Drift-triggered": "No new model today: the last new model went live less than "
        "{cooldown} days ago, so retraining waits.",
        "Periodic": "No extra retraining: this strategy retrains only on its schedule.",
        "Static": "No retraining: this strategy never retrains.",
        "Live": "In daily operation the Drift-triggered strategy would now train a new model "
        "and test it on the latest labeled days (see the Monitoring replay).",
    },
}
HOLD_NOTE = {"en": "Today's automatic decisions are held until the data team fixes the feed."}


def plain_evidence(reason, record):
    import re

    current = record.get("model in use") or "in use"
    rules = [
        (
            r"^labeled days (\S+): recall (\d+)% \(reference (\d+)%\), PR-AUC ([\d.]+) "
            r"\(reference ([\d.]+)\)$",
            lambda m: (
                f"Current model {current}, labeled days {m[1]}: recall {m[2]}% (its reference "
                f"{m[3]}%), PR-AUC {m[4]} (its reference {m[5]})"
            ),
        ),
        (
            r"^challenger trained on ([\d,]+) rows: holdout PR-AUC ([\d.]+) vs champion "
            r"([\d.]+)(.*)$",
            lambda m: (
                f"New candidate model (trained on {m[1]} rows), tested on the newest labeled "
                f"days: PR-AUC {m[2]}, "
                f"against {m[3]} for the current model on the same days{m[4]}"
            ),
        ),
        (
            r"^feature drift: PSI ([\d.]+) on (\w+)$",
            lambda m: (
                f"Data drift: PSI (population stability index) {m[1]} on the feature `{m[2]}` "
                "compared with the recent normal"
            ),
        ),
        (
            r"^PSI ([\d.]+) on (\w+) \(reported only, not a WATCH signal on its own\)$",
            lambda m: (
                f"PSI (population stability index) {m[1]} on the feature `{m[2]}`, reported "
                "for information only (on its own it does not make the day WATCH)"
            ),
        ),
        (
            r"^explanations changed: drain_ratio share (\d+)% vs (\d+)% for this model$",
            lambda m: (
                "Alert explanations changed: the share of balance moved (`drain_ratio`) is "
                f"{m[1]}% today, against {m[2]}% for the model in use"
            ),
        ),
        (
            r"^explanations changed: drain_ratio share (\d+)% vs (\d+)% normally$",
            lambda m: (
                "Alert explanations changed: the share of balance moved (`drain_ratio`) is "
                f"{m[1]}% today, against {m[2]}% normally"
            ),
        ),
        (
            r"^alert rate is ([\d.]+)× normal \(([\d.]+%)\)$",
            lambda m: (
                f"Alert rate {m[2]} of transactions, "
                + ("less than 0.1×" if float(m[1]) < 0.05 else f"{m[1]}×")
                + " the recent normal"
            ),
        ),
        (
            r"^volume is (\d+)% of normal \(([\d,]+) transactions\)$",
            lambda m: f"Volume {m[2]} transactions, {m[1]}% of the recent normal",
        ),
        (
            r"^median amount is ([\d.]+)× normal → possible unit or currency error( → "
            r"automatic decisions held until the feed is fixed)?$",
            lambda m: (
                f"Median amount {m[1]}× the recent normal: a possible unit or currency error"
                + ("; automatic decisions are held until the feed is fixed" if m[2] else "")
            ),
        ),
        (
            r"^labeled day\(s\) (.+) excluded \(data incident\)$",
            lambda m: f"Labeled day(s) {m[1]} left out of the performance check (data incident)",
        ),
        (
            r"^low volume lasted (\d+) days → (.*)$",
            lambda m: f"Low volume lasted {m[1]} days: {m[2]}",
        ),
    ]
    for pattern, fn in rules:
        m = re.match(pattern, reason)
        if m:
            return fn(m)
    return reason[:1].upper() + reason[1:]


def decision_facts(record, config=None):
    keep = [
        "scenario",
        "day",
        "decision",
        "model in use",
        "model from tomorrow",
        "transactions",
        "volume ratio",
        "alert rate",
        "alert rate ratio",
        "amount ratio",
        "max PSI",
        "PSI feature",
        "drain share",
        "labeled days",
        "labeled fraud",
        "delayed recall",
        "delayed PR-AUC",
        "challenger PR-AUC",
        "champion PR-AUC",
    ]
    facts = {k.replace(" ", "_").replace("-", "_").lower(): record.get(k) for k in keep}
    parts = []
    for r in str(record.get("reasons", "")).split(" · "):
        if r == "COLLAPSED" and parts:
            parts[-1] += " (the new model COLLAPSED)"
        elif r and r != "all signals within limits":
            parts.append(r)
    facts["engine_reasons"] = parts
    facts["evidence"] = [plain_evidence(r, record) for r in parts] or [
        "All signals are within their limits"
    ]
    facts["strategy"] = record.get("strategy") or "Drift-triggered"
    facts["held"] = str(record.get("held", False)) == "True"
    facts["cooldown_days"] = int((config or {}).get("COOLDOWN_DAYS", 3))
    if config:
        facts["reference_drain_share"] = round(
            config.get("reference", {}).get("drain_share", float("nan")), 1
        )
    return facts


def _num(v):
    return v is not None and not (isinstance(v, float) and np.isnan(v))


def decision_parts(facts, lang="en"):
    d, day = facts["decision"], facts["day"]
    head = f"**Day {day} — {d}**: {DECISION_HEADLINES['en'].get(d, '')}"
    if d == "PERFORMANCE DROP":
        head += " " + DROP_NEXT_STEP["en"].get(facts.get("strategy", "Drift-triggered"), "").format(
            cooldown=facts.get("cooldown_days", 3)
        )
    if facts.get("held"):
        head += " " + HOLD_NOTE["en"]
    foot = ""
    if d == "RETRAINED":
        foot = (
            f"Model change: {facts['model_in_use']} → {facts['model_from_tomorrow']}, from "
            "tomorrow after approval."
        )
    return head, "\n".join(["Evidence:"] + [f"- {e}" for e in facts["evidence"]]), foot


def decision_template(facts, lang="en"):
    return _join(*decision_parts(facts, lang))


def scenario_facts(log, daily, scenario, compare="Static"):
    rows = log[(log["scenario"] == scenario) & (log["strategy"] == "Drift-triggered")].sort_values(
        "day"
    )

    def rate(d):
        return (
            round(float(d["caught"].sum() / max(1, d["fraud"].sum())), 4),
            round(float(d["money caught"].sum() / max(1, d["fraud money"].sum())), 4),
        )

    ours = daily[(daily["scenario"] == scenario) & (daily["strategy"] == "Drift-triggered")]
    base = daily[(daily["scenario"] == scenario) & (daily["strategy"] == compare)]

    def first(name):
        return (
            int(rows.loc[rows["decision"] == name, "day"].min())
            if (rows["decision"] == name).any()
            else None
        )

    held = (
        ours["held"].astype(str).eq("True")
        if "held" in ours
        else pd.Series(False, index=ours.index)
    )
    return {
        "scenario": scenario,
        "first_day": int(rows["day"].min()),
        "last_day": int(rows["day"].max()),
        "decision_counts": {k: int(v) for k, v in rows["decision"].value_counts().items()},
        "first_data_check": first("DATA CHECK"),
        "first_performance_problem": min(
            [
                x
                for x in [first("PERFORMANCE DROP"), first("RETRAIN REJECTED"), first("RETRAINED")]
                if x
            ],
            default=None,
        ),
        "retrained_days": [int(x) for x in rows.loc[rows["decision"] == "RETRAINED", "day"]],
        "rejected_days": [int(x) for x in rows.loc[rows["decision"] == "RETRAIN REJECTED", "day"]],
        "held_days": [int(x) for x in ours.loc[held, "day"]],
        "models_used": int(ours["model"].nunique()),
        "recall": rate(ours)[0],
        "money_caught": rate(ours)[1],
        "compare_strategy": compare,
        "compare_recall": rate(base)[0],
        "compare_money_caught": rate(base)[1],
    }


def scenario_parts(f, lang="en"):
    c = f["decision_counts"]

    def days(xs):
        return ", ".join(map(str, xs)) if xs else ("—")

    head = (
        f"**{f['scenario']} — days {f['first_day']}–{f['last_day']}**: the system caught "
        f"{f['recall']:.1%} of fraud cases and "
        f"{f['money_caught']:.1%} of fraud money with {f['models_used']} model(s), against "
        f"{f['compare_recall']:.1%} and "
        f"{f['compare_money_caught']:.1%} for the {f['compare_strategy']} strategy."
    )
    body = [
        "- Decisions: " + ", ".join(f"{k} × {v}" for k, v in c.items()),
        f"- First data check: day {f['first_data_check'] or '—'}; first performance problem: "
        f"day {f['first_performance_problem'] or '—'}",
        f"- Retraining accepted on days {days(f['retrained_days'])}; rejected on days "
        f"{days(f['rejected_days'])}",
    ]
    if f.get("held_days"):
        body.append(f"- Automatic decisions held on days {days(f['held_days'])}")
    return head, "\n".join(body), ""


def scenario_template(f, lang="en"):
    return _join(*scenario_parts(f, lang))


PARTS = {"alert": alert_parts, "decision": decision_parts, "scenario": scenario_parts}

AUDIENCE = {
    "alert": "a fraud analyst who must act on this alert in seconds",
    "decision": "a risk manager reading the daily monitoring report",
    "scenario": "a bank risk committee",
}

DECISION_WORDS = [
    "REVIEW",
    "PASS",
    "OK",
    "WATCH",
    "DATA CHECK",
    "NEW BASELINE",
    "PERFORMANCE DROP",
    "RETRAIN REJECTED",
    "RETRAINED",
]
ACTION_PATTERN = (
    r"\b(investigat\w*|escalat\w*|block(?:s|ed|ing)?|freez\w*|contact\w*|approv\w*|reject\w*|deploy\w*|"
    r"releas\w*|verif\w*|confirm\w*|flag(?:s|ged|ging)?|notif\w*|recommend\w*|should|must|advis\w*|urg\w*)\b"
)
JUDGEMENT_PATTERN = (
    r"\b(extreme\w*|unusual\w*|suspicious\w*|business hours|evening|morning|night\w*|"
    r"notabl\w*|alarming\w*|critical\w*|sever\w*|huge|massive|high-risk|low-risk|not "
    r"yet|standard|typical\w*|"
    r"poor\w*|strong\w*|weak\w*|significant\w*|sharp\w*|dramatic\w*|slight\w*)\b"
)
DIRECTION_PATTERN = (
    r"\b(higher|lower\w*|above|below|up|down|increas\w*|decreas\w*|rose|rise[ns]?|fell|fall(?:s|en|ing)?|"
    r"drop(?:s|ped|ping)?|grow\w*|declin\w*|exceed\w*|more|less|fewer|greater|smaller)\b"
)
CURRENCY_PATTERN = r"([$€£¥₹]|\b(?:USD|EUR|GBP|SAR|dollars?|euros?|pounds?|riyals?)\b)"


def _prompt_facts(kind, facts):
    if kind == "decision":
        return {
            k: facts.get(k)
            for k in [
                "scenario",
                "day",
                "decision",
                "model_in_use",
                "model_from_tomorrow",
                "evidence",
            ]
        }
    return facts


def build_prompt(kind, facts, lang, draft, max_words=120):
    head, body, foot = PARTS[kind](facts, lang)
    system = (
        "You rewrite the evidence part of a message from a bank fraud-detection system. "
        "The system itself writes the decision line and the next step and adds them around "
        "your text, so do not write them. "
        "Use ONLY the facts in the JSON and the draft evidence. Keep every number exactly as "
        "written and keep each number "
        "attached to the same model, day and feature as in the draft. Do not add any number, "
        "cause, judgement "
        "(such as large, unusual, late, notable), advice, action or decision word. "
        f"Write in English, at most {max_words} words, as short bullet points."
    )
    user = (
        f"Facts (JSON):\n{json.dumps(_prompt_facts(kind, facts), default=str)}\n\n"
        f"Draft evidence:\n{body}\n\n"
        f"Rewrite the draft evidence for {AUDIENCE[kind]}: same facts, clearer wording, no "
        "decision and no next step."
    )
    return system, user


def _numbers(text):
    import re

    text = str(text)
    out = []
    for m in re.findall(r"\d[\d,]*(?:\.\d+)?", text):
        with contextlib.suppress(ValueError):
            out.append(float(m.replace(",", "")))
    return out


def _fact_values(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _fact_values(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _fact_values(v)
    elif isinstance(obj, (int, float, np.integer, np.floating)) and not isinstance(obj, bool):
        if not np.isnan(obj):
            yield float(obj)
    elif isinstance(obj, str):
        yield from _numbers(obj)


def _stems(pattern, text):
    import re

    return {m.lower()[:5] for m in re.findall(pattern, str(text), flags=re.IGNORECASE)}


def check_grounding(text, facts, draft="", max_words=180, part="full", body_draft=""):
    import re

    allowed = list(_fact_values(facts)) + _numbers(draft)
    allowed += [v * 100 for v in allowed if abs(v) <= 1.5]

    def known(n):
        if n <= 10 and float(n).is_integer():
            return True
        return any(abs(n - v) <= max(0.006, 0.02 * abs(v)) for v in allowed)

    problems = list(
        dict.fromkeys(f"number not in the facts: {n:,.10g}" for n in _numbers(text) if not known(n))
    )
    for token in re.findall(r"\d[\d,]*\.\d+", str(text)):
        n = float(token.replace(",", ""))
        if n <= 10 and not any(abs(n - v) <= max(0.006, 0.02 * abs(v)) for v in allowed):
            problems.append(f"number not in the facts: {token}")
    problems = list(dict.fromkeys(problems))
    decision = facts.get("decision")
    if part == "full":
        if decision and decision not in text:
            problems.append(f'decision word "{decision}" missing')
        for other in {"REVIEW", "PASS"} - {decision}:
            if decision in ("REVIEW", "PASS") and other in text:
                problems.append(f'contradicting decision word "{other}"')
        reference = draft
    else:
        reference = body_draft
        for w in DECISION_WORDS:
            if re.search(rf"\b{w}\b", str(text)) and not re.search(rf"\b{w}\b", str(reference)):
                problems.append(f'decision word added: "{w}"')
    for label, pattern in [
        ("action", ACTION_PATTERN),
        ("judgement", JUDGEMENT_PATTERN),
        ("direction", DIRECTION_PATTERN),
        ("currency", CURRENCY_PATTERN),
    ]:
        extra = _stems(pattern, text) - _stems(pattern, reference)
        if extra:
            found = sorted(
                {
                    m
                    for m in re.findall(pattern, str(text), flags=re.IGNORECASE)
                    if m.lower()[:5] in extra
                }
            )
            problems.append(f"{label} word not in the draft: {', '.join(found)}")
    words = len(str(text).split())
    if words > max_words:
        problems.append(f"too long: {words} words")
    if not str(text).strip():
        problems.append("empty text")
    return {"ok": not problems, "problems": problems}


class TextGenerator:
    def __init__(
        self,
        backend="auto",
        ollama_model="granite4.1:8b",
        hf_model="ibm-granite/granite-4.1-3b",
        ollama_url="http://localhost:11434",
        max_new_tokens=350,
        verbose=True,
    ):
        self.ollama_model, self.ollama_url, self.max_new_tokens = (
            ollama_model,
            ollama_url,
            max_new_tokens,
        )
        self.hf_model, self.backend, self.note = hf_model, "template", ""
        order = ["ollama", "transformers"] if backend == "auto" else [backend]
        for name in order:
            if name == "template":
                break
            ok, note = getattr(self, f"_init_{name}")()
            self.note += f"{name}: {note}\n"
            if ok:
                self.backend = name
                break
        if verbose:
            print(
                self.note
                + f"→ backend: {self.backend}"
                + (f" ({self.model_name})" if self.backend != "template" else "")
            )

    @property
    def model_name(self):
        return {"ollama": self.ollama_model, "transformers": self.hf_model}.get(
            self.backend, "templates"
        )

    def _init_ollama(self):
        import urllib.request

        try:
            with urllib.request.urlopen(f"{self.ollama_url}/api/tags", timeout=2) as r:
                names = [m["name"] for m in json.loads(r.read())["models"]]
        except Exception as e:
            return False, f"not reachable ({type(e).__name__})"

        def short(n):
            return n.split("/")[-1]

        match = [n for n in names if short(n) == short(self.ollama_model)] or [
            n for n in names if short(n).split(":")[0] == short(self.ollama_model).split(":")[0]
        ]
        if not match:
            return (
                False,
                f"running, but model {self.ollama_model} not pulled (have: "
                f"{', '.join(names) or 'none'})",
            )
        self.ollama_model = match[0]
        return True, f"using {self.ollama_model}"

    def _init_transformers(self):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except Exception as e:
            return False, f"not installed ({type(e).__name__})"
        cuda = torch.cuda.is_available()
        self.hf_model = self.hf_model or "ibm-granite/granite-4.1-3b"
        dtype = (
            (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
            if cuda
            else torch.float32
        )
        try:
            self._tok = AutoTokenizer.from_pretrained(self.hf_model)
            try:
                self._lm = AutoModelForCausalLM.from_pretrained(self.hf_model, dtype=dtype)
            except TypeError:
                self._lm = AutoModelForCausalLM.from_pretrained(self.hf_model, torch_dtype=dtype)
            self._lm.to("cuda" if cuda else "cpu").eval()
        except Exception as e:
            return False, f"could not load {self.hf_model} ({type(e).__name__}: {str(e)[:120]})"
        return True, f"loaded {self.hf_model} on {'GPU' if cuda else 'CPU'}"

    def generate(self, system, user):
        if self.backend == "ollama":
            import urllib.request

            body = json.dumps(
                {
                    "model": self.ollama_model,
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "options": {"temperature": 0, "num_predict": self.max_new_tokens},
                }
            ).encode()
            req = urllib.request.Request(
                f"{self.ollama_url}/api/chat",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())["message"]["content"].strip()
        if self.backend == "transformers":
            import torch

            msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            enc = self._tok.apply_chat_template(
                msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True
            )
            enc = {k: v.to(self._lm.device) for k, v in enc.items()}
            pad = (
                self._tok.pad_token_id
                if self._tok.pad_token_id is not None
                else self._tok.eos_token_id
            )
            with torch.no_grad():
                out = self._lm.generate(
                    **enc, max_new_tokens=self.max_new_tokens, do_sample=False, pad_token_id=pad
                )
            return self._tok.decode(
                out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True
            ).strip()
        raise RuntimeError("template backend has no generator")


def write_explanation(kind, facts, lang="en", generator=None, max_words=120):
    start = time.perf_counter()
    head, body, foot = PARTS[kind](facts, lang)
    draft = _join(head, body, foot)
    result = {
        "kind": kind,
        "lang": lang,
        "draft": draft,
        "text": draft,
        "source": "template",
        "check": None,
        "llm_text": None,
        "frame": {"head": head, "body": body, "foot": foot},
    }
    if generator is not None and generator.backend != "template":
        system, user = build_prompt(kind, facts, lang, draft, max_words)
        try:
            text = generator.generate(system, user).strip()
            check = check_grounding(
                text, facts, draft, max_words=int(max_words * 1.5), part="body", body_draft=body
            )
        except Exception as e:
            text, check = (
                None,
                {
                    "ok": False,
                    "problems": [
                        f"generation failed: {type(e).__name__}: {str(e)[:120]}".rstrip(": ")
                    ],
                },
            )
        result.update(llm_text=text, check=check)
        if check["ok"]:
            result.update(text=_join(head, text, foot), source=generator.backend)
        else:
            result["source"] = "template (LLM failed the check)"
    result["latency_ms"] = round((time.perf_counter() - start) * 1000, 4)
    return result
