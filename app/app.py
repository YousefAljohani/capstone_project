import html
import json
import re
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from fraud_detection import toolkit as ft
from fraud_detection.config import load_config

SETTINGS = load_config()  # folders and data paths from configs/config.yaml
MODELS_DIR = Path(SETTINGS["paths"]["models_dir"])
REPORTS_DIR = Path(SETTINGS["paths"]["reports_dir"])
DATA_DIR = Path(SETTINGS["paths"]["processed_dir"])
PAYSIM_CSV = Path(SETTINGS["paysim_data"]["raw_path"])
CANDIDATES = {
    "LightGBM": ("ps_lightgbm.joblib", "Boosted trees"),
    "XGBoost": ("ps_xgboost.joblib", "Boosted trees"),
    "CatBoost": ("ps_catboost.joblib", "Boosted trees"),
    "LightGBM (tuned)": ("ps_lightgbm_tuned.joblib", "Boosted trees"),
    "XGBoost (tuned)": ("ps_xgboost_tuned.joblib", "Boosted trees"),
    "CatBoost (tuned)": ("ps_catboost_tuned.joblib", "Boosted trees"),
    "Random Forest": ("ps_random_forest.joblib", "Bagged trees"),
    "Logistic Regression": ("ps_logistic_regression.joblib", "Linear"),
    "TabM": ("ps_tabm.pt", "Neural network (03d)"),
}
BACKGROUND_ROWS = 100
DECISION_COLORS = {
    "REVIEW": "#C44E52",
    "PASS": "#55A868",
    "OK": "#55A868",
    "WATCH": "#DD8452",
    "DATA CHECK": "#C44E52",
    "NEW BASELINE": "#4C72B0",
    "PERFORMANCE DROP": "#DD8452",
    "RETRAIN REJECTED": "#8C8C8C",
    "RETRAINED": "#4C72B0",
}
STRATEGY_COLORS = {"Static": "#8C8C8C", "Periodic": "#DD8452", "Drift-triggered": "#4C72B0"}

st.set_page_config(page_title="Fraud Detection PoC", page_icon="🛡️", layout="wide")


@st.cache_resource
def load_main():
    return ft.load_main_model(str(MODELS_DIR), str(REPORTS_DIR))


DEFAULT_OLLAMA, DEFAULT_HF = "granite4.1:8b", "ibm-granite/granite-4.1-3b"
LLM_AUTO, LLM_OTHER = "Auto (Ollama, then Hugging Face)", "Other model…"


@st.cache_resource(
    max_entries=1,
    show_spinner="Loading the language model (the first time can take a few minutes)…",
)
def load_generator(backend, ollama_model=DEFAULT_OLLAMA, hf_model=DEFAULT_HF):
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return ft.TextGenerator(backend, ollama_model, hf_model, verbose=False)


@st.cache_data(ttl=30)
def ollama_models():
    import urllib.request

    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2) as r:
            return sorted(m["name"] for m in json.loads(r.read())["models"])
    except Exception:
        return None


def choose_llm():
    installed = ollama_models()
    options = (
        [LLM_AUTO]
        + [f"Ollama · {m}" for m in installed or []]
        + [f"Hugging Face · {DEFAULT_HF}", LLM_OTHER]
    )
    choice = st.selectbox(
        "Language model",
        options,
        help="Ollama models run in the Ollama app (install from ollama.com, "
        "then `ollama pull <name>`). "
        "Hugging Face models are downloaded the first time and run "
        "inside this app. Only one model is kept in memory.",
    )
    if installed is None:
        st.caption("Ollama is not running, so only Hugging Face models are available.")
    if choice == LLM_AUTO:
        return load_generator("auto")
    if choice.startswith("Ollama · "):
        return load_generator("ollama", ollama_model=choice.split(" · ", 1)[1])
    if choice.startswith("Hugging Face · "):
        return load_generator("transformers", hf_model=choice.split(" · ", 1)[1])
    source = st.radio("Source", ["Hugging Face", "Ollama"], horizontal=True)
    name = st.text_input(
        "Model name",
        placeholder="e.g. Qwen/Qwen3-4B-Instruct-2507"
        if source == "Hugging Face"
        else "e.g. qwen3.5:9b",
    )
    if not name.strip():
        st.caption("Type a model name, then press Enter.")
        return None
    if source == "Ollama":
        return load_generator("ollama", ollama_model=name.strip())
    return load_generator("transformers", hf_model=name.strip())


def model_features(model, fallback):
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    for attr in ("feature_names_in_", "feature_name_", "feature_names_"):
        names = getattr(est, attr, None)
        if names is not None and len(names):
            return [str(n) for n in names]
    return list(fallback)


def load_tabm():
    import torch
    from tabm import TabM

    quantile = joblib.load(MODELS_DIR / "ps_tabm_quantile.joblib")
    features = model_features(quantile, MAIN["features"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = TabM.make(n_num_features=len(features), d_out=1)
    net.load_state_dict(torch.load(MODELS_DIR / "ps_tabm.pt", map_location="cpu"))
    net.to(device).eval()

    def proba(X):
        Z = quantile.transform(X[features]).astype("float32")
        out = []
        with torch.no_grad():
            for i in range(0, len(Z), 16_384):
                logits = net(torch.as_tensor(Z[i : i + 16_384], device=device)).squeeze(-1)
                out.append(torch.sigmoid(logits).mean(dim=1).cpu())
        return torch.cat(out).numpy()

    return proba, features


@st.cache_resource(
    show_spinner="Preparing the comparison model: choosing its threshold on the validation days…"
)
def load_candidate(name):
    from sklearn.metrics import average_precision_score

    import __main__

    __main__.signed_log1p = ft.signed_log1p
    file, family = CANDIDATES[name]
    if name == "TabM":
        model, (proba, features) = None, load_tabm()
    else:
        model = joblib.load(MODELS_DIR / file)
        features = model_features(model, MAIN["features"])

        def proba(X):
            return model.predict_proba(X[features])[:, 1]

    val = ft.add_bank_features(pd.read_parquet(DATA_DIR / "ps_val.parquet"))
    y = val[MAIN.get("target", "isFraud")].to_numpy()
    scores = proba(val)
    entry = {
        "name": name,
        "family": family,
        "model": model,
        "features": features,
        "threshold": ft.best_f1_threshold(y, scores),
        "val_pr_auc": float(average_precision_score(y, scores)),
        "official": False,
        "proba_fn": None,
    }
    if family != "Boosted trees":
        entry["proba_fn"] = proba
        entry["background"] = val[features].sample(BACKGROUND_ROWS, random_state=0)
    return entry


@st.cache_data(show_spinner=False)
def official_val_pr_auc():
    from sklearn.metrics import average_precision_score

    val = ft.add_bank_features(pd.read_parquet(DATA_DIR / "ps_val.parquet"))
    return float(
        average_precision_score(
            val[MAIN.get("target", "isFraud")],
            MAIN["model"].predict_proba(val[MAIN["features"]])[:, 1],
        )
    )


def predict(m, X):
    return (
        m["proba_fn"](X)
        if m.get("proba_fn") is not None
        else m["model"].predict_proba(X[m["features"]])[:, 1]
    )


def explain_method(m):
    if m.get("proba_fn") is not None:
        return f"exact Shapley values against {BACKGROUND_ROWS} validation rows (log-odds)"
    return "exact TreeSHAP (log-odds)"


@st.cache_data(show_spinner=False)
def load_test_days():
    test = ft.add_bank_features(pd.read_parquet(DATA_DIR / "ps_test.parquet"))
    days = test["day"].nunique() if "day" in test.columns else 3
    return test, days


@st.cache_data(show_spinner="Scoring the test days with this model (once per model)…")
def test_scores(name):
    test, _ = load_test_days()
    m = MAIN if name == MAIN["name"] else load_candidate(name)
    return predict(m, test)


def threshold_impact(name, threshold):
    test, days = load_test_days()
    y = test[MAIN.get("target", "isFraud")].to_numpy() == 1
    amount = test["amount"].to_numpy(dtype="float64")
    alert = test_scores(name) >= threshold
    tp, fp, fn = (alert & y).sum(), (alert & ~y).sum(), (~alert & y).sum()
    return {
        "Alerts per day": f"{alert.sum() / days:,.0f}",
        "False alarms per day": f"{fp / days:,.1f}",
        "Fraud missed per day": f"{fn / days:,.1f}",
        "Recall (fraud cases caught)": f"{tp / max(1, y.sum()):.1%}",
        "Precision (alerts that are fraud)": f"{tp / max(1, alert.sum()):.1%}"
        if alert.sum()
        else "—",
        "Money caught": f"{amount[alert & y].sum() / max(1, amount[y].sum()):.1%}",
    }


def available_candidates():
    if not (DATA_DIR / "ps_val.parquet").exists():
        return []
    names = [
        n for n, (f, _) in CANDIDATES.items() if (MODELS_DIR / f).exists() and n != MAIN["name"]
    ]
    if "TabM" in names:
        try:
            pass
        except Exception:
            names.remove("TabM")
    return names


@st.cache_data
def load_json(name):
    path = REPORTS_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.cache_data
def load_csv(name):
    path = REPORTS_DIR / name
    return pd.read_csv(path) if path.exists() else None


LIVE_INCIDENTS = ["None", "Currency error", "Data outage", "Partial drain"]


@st.cache_data(show_spinner="Loading days 13–30…")
def live_days():
    frames = [
        pd.read_parquet(DATA_DIR / f"ps_{s}.parquet")
        for s in ["val", "test", "monitor"]
        if (DATA_DIR / f"ps_{s}.parquet").exists()
    ]
    stream = ft.add_bank_features(pd.concat(frames, ignore_index=True))
    return {int(d): g.reset_index(drop=True) for d, g in stream.groupby("day")}


@st.cache_data(
    show_spinner="Reading day 31 from paysim.csv (once; saved to data/processed/ps_day31.parquet)…"
)
def day_31():
    cache = DATA_DIR / "ps_day31.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    raw = PAYSIM_CSV
    if not raw.exists():
        return None
    parts = [
        c[(c["step"] > 720) & c["type"].isin(["TRANSFER", "CASH_OUT"])]
        for c in pd.read_csv(
            raw,
            chunksize=500_000,
            usecols=["step", "type", "amount", "oldbalanceOrg", "oldbalanceDest", "isFraud"],
        )
    ]
    d = pd.concat(parts, ignore_index=True)
    d["day"] = ((d["step"] - 1) // 24 + 1).astype("int16")
    d["hour"] = ((d["step"] - 1) % 24).astype("int8")
    d["is_transfer"] = (d["type"] == "TRANSFER").astype("int8")
    d = d[d["day"] == 31].drop(columns=["step", "type"]).reset_index(drop=True)
    d.to_parquet(cache, index=False)
    return d


def psi(ref_values, cur_values, bins=10):
    ref_values, cur_values = (
        np.asarray(ref_values, dtype=float),
        np.asarray(cur_values, dtype=float),
    )
    if len(cur_values) == 0:
        return np.nan
    if len(np.unique(ref_values)) <= 10:
        cats = np.unique(np.concatenate([ref_values, cur_values]))
        r = np.array([(ref_values == c).mean() for c in cats])
        c = np.array([(cur_values == c).mean() for c in cats])
    else:
        edges = np.unique(np.quantile(ref_values, np.linspace(0, 1, bins + 1)))
        r = np.histogram(np.clip(ref_values, edges[0], edges[-1]), edges)[0] / len(ref_values)
        c = np.histogram(np.clip(cur_values, edges[0], edges[-1]), edges)[0] / len(cur_values)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def alerts_of(day):
    return MAIN["model"].predict_proba(day[MAIN["features"]])[:, 1] >= MAIN["threshold"]


def normal_entry(t, day, cfg):
    n = min(50_000 // cfg["REF_WINDOW"], len(day))
    return {
        "day": t,
        "volume": len(day),
        "alert_rate": float(alerts_of(day).mean()),
        "median_amount": float(day["amount"].median()),
        "sample": day[MAIN["features"]].sample(n, random_state=42),
    }


def recent_reference(normal, cfg):
    start = cfg["reference"]["alert_rate"]
    return {
        "volume": float(np.median([n["volume"] for n in normal])),
        "alert_rate": max(
            float(np.median([n["alert_rate"] for n in normal])), start / cfg["ALERT_RATE_FACTOR"]
        ),
        "median_amount": float(np.median([n["median_amount"] for n in normal])),
        "sample": pd.concat([n["sample"] for n in normal], ignore_index=True),
    }


@st.cache_data(
    show_spinner="Replaying the real days before the chosen day to rebuild the recent normal…"
)
def state_before(t):
    cfg, days = load_json("ps_monitoring_config.json"), live_days()
    normal = [normal_entry(d, days[d], cfg) for d in range(13, 18) if d in days]
    pending, streak, bad = [], 0, set()
    for d in range(18, t):
        if d not in days:
            continue
        ref = recent_reference(normal, cfg)
        day = days[d]
        low = len(day) / ref["volume"] < cfg["VOLUME_MIN"]
        ratio = day["amount"].median() / ref["median_amount"]
        unit = not (1 / cfg["UNIT_FACTOR"] <= ratio <= cfg["UNIT_FACTOR"])
        streak = streak + 1 if low else 0
        entry = normal_entry(d, day, cfg)
        if unit or low:
            bad.add(d)
            pending = pending + [entry] if low and not unit else []
            if low and not unit and streak >= cfg["PERSIST_DAYS"]:
                bad -= set(range(d - cfg["PERSIST_DAYS"] + 1, d + 1))
                normal, pending, streak = pending[-cfg["PERSIST_DAYS"] :], [], 0
        else:
            pending, normal = [], (normal + [entry])[-cfg["REF_WINDOW"] :]
    return normal, pending, streak, bad


def inject(day, incident, value, seed=42):
    g = day.copy()
    g["amount"] = g["amount"].astype("float64")
    if incident == "Currency error":
        g["amount"] = g["amount"] * value
    elif incident == "Data outage":
        g = g.sample(frac=value, random_state=seed).reset_index(drop=True)
    elif incident == "Partial drain":
        rng = np.random.default_rng(seed)
        m = (g["isFraud"] == 1) & (g["oldbalanceOrg"] > 0)
        g.loc[m, "amount"] = g.loc[m, "oldbalanceOrg"] * rng.uniform(value[0], value[1], m.sum())
    return ft.add_bank_features(g)


def drain_share(rows):
    feats = MAIN["features"]
    if "drain_ratio" not in feats or len(rows) < 5:
        return np.nan
    sv, _ = ft.contributions(MAIN["model"], rows[feats])
    v = np.abs(sv).mean(axis=0)
    return float(v[feats.index("drain_ratio")] / v.sum() * 100)


def labeled_performance(rows):
    y = rows["isFraud"].to_numpy() == 1
    if y.sum() == 0:
        return {"fraud": 0, "recall": np.nan, "pr_auc": np.nan}
    from sklearn.metrics import average_precision_score

    s = MAIN["model"].predict_proba(rows[MAIN["features"]])[:, 1]
    return {
        "fraud": int(y.sum()),
        "recall": float(((s >= MAIN["threshold"]) & y).sum() / y.sum()),
        "pr_auc": float(average_precision_score(y, s)),
    }


def run_live_day(t, day, cfg):
    normal, pending, streak, bad = state_before(t)
    ref = recent_reference(normal, cfg)
    feats, refs = MAIN["features"], cfg["reference"]
    alerts = alerts_of(day)
    psis = {f: psi(ref["sample"][f], day[f]) for f in feats}
    decisive = {f: v for f, v in psis.items() if f not in cfg["PSI_REPORT_ONLY"]}
    reported = {f: v for f, v in psis.items() if f in cfg["PSI_REPORT_ONLY"]}
    worst = max(decisive, key=lambda f: -1 if np.isnan(decisive[f]) else decisive[f])
    info_f = max(reported, key=reported.get) if reported else None
    sig = {
        "transactions": len(day),
        "volume ratio": len(day) / ref["volume"],
        "alert rate": float(alerts.mean()) if len(day) else np.nan,
        "alert rate ratio": (float(alerts.mean()) / ref["alert_rate"]) if len(day) else np.nan,
        "amount ratio": float(day["amount"].median()) / ref["median_amount"],
        "max PSI": decisive[worst],
        "PSI feature": worst,
        "drain share": drain_share(day[alerts]),
    }
    unit = not (1 / cfg["UNIT_FACTOR"] <= sig["amount ratio"] <= cfg["UNIT_FACTOR"])
    low = sig["volume ratio"] < cfg["VOLUME_MIN"]
    held = cfg.get("HOLD_ON_UNIT_ERROR", True) and unit
    decision, reasons = "OK", []
    if unit:
        reasons.append(
            f"median amount is {sig['amount ratio']:.2f}× normal → possible unit or "
            "currency error"
            + (" → automatic decisions held until the feed is fixed" if held else "")
        )
    if low:
        reasons.append(f"volume is {sig['volume ratio']:.0%} of normal ({len(day):,} transactions)")
    if unit or low:
        decision = "DATA CHECK"
        if low and not unit and streak + 1 >= cfg["PERSIST_DAYS"]:
            decision = "NEW BASELINE"
            reasons.append(
                f"low volume lasted {cfg['PERSIST_DAYS']} days → confirmed as the new normal"
            )
    drift = []
    if not (1 / cfg["ALERT_RATE_FACTOR"] <= sig["alert rate ratio"] <= cfg["ALERT_RATE_FACTOR"]):
        drift.append(
            f"alert rate is {sig['alert rate ratio']:.1f}× normal ({sig['alert rate']:.2%})"
        )
    if sig["max PSI"] > cfg["PSI_LIMIT"]:
        drift.append(f"feature drift: PSI {sig['max PSI']:.2f} on {sig['PSI feature']}")
    info = []
    if info_f and reported[info_f] > cfg["PSI_LIMIT"]:
        info.append(
            f"PSI {reported[info_f]:.2f} on {info_f} (reported only, not a WATCH signal on its own)"
        )
    if (
        not np.isnan(sig["drain share"])
        and abs(sig["drain share"] - refs["drain_share"]) > cfg["EXPL_SHIFT"]
    ):
        drift.append(
            f"explanations changed: drain_ratio share {sig['drain share']:.0f}% vs "
            f"{refs['drain_share']:.0f}% for this model"
        )
    known = t - cfg["LABEL_DELAY"]
    days = live_days()
    labeled_days = [d for d in range(known - 2, known + 1) if d in days and d not in bad]
    skipped = [d for d in range(known - 2, known + 1) if d in bad]
    perf = (
        labeled_performance(pd.concat([days[d] for d in labeled_days], ignore_index=True))
        if labeled_days
        else {"fraud": 0, "recall": np.nan, "pr_auc": np.nan}
    )
    enough = perf["fraud"] >= cfg["MIN_LABELED_FRAUD"]
    drop = enough and (
        perf["recall"] < refs["recall"] - cfg["RECALL_DROP"]
        or perf["pr_auc"] < refs["pr_auc"] - cfg["PRAUC_DROP"]
    )
    if decision == "OK":
        if drop:
            reasons.append(
                f"labeled days {known - 2}–{known}: recall {perf['recall']:.0%} "
                f"(reference {refs['recall']:.0%}), "
                f"PR-AUC {perf['pr_auc']:.3f} (reference {refs['pr_auc']:.3f})"
            )
            decision = "PERFORMANCE DROP"
        elif drift:
            decision = "WATCH"
    reasons += drift + info
    if skipped:
        reasons.append(f"labeled day(s) {', '.join(map(str, skipped))} excluded (data incident)")
    if not enough:
        reasons.append(
            f"only {perf['fraud']} labeled fraud cases in days {known - 2}–{known} "
            "→ performance not judged"
        )
    version = f"{MAIN['name']}"
    record = {
        "scenario": "Live day",
        "strategy": "Live",
        "day": t,
        "decision": decision,
        "reasons": " · ".join(reasons) if reasons else "all signals within limits",
        "model in use": version,
        "model from tomorrow": version,
        "held": held,
        **sig,
        "labeled days": f"{known - 2}–{known}",
        "labeled fraud": perf["fraud"],
        "delayed recall": perf["recall"],
        "delayed PR-AUC": perf["pr_auc"],
    }
    return record, ref, alerts


def md_to_html(text):
    out, items = [], []
    for line in text.splitlines():
        line = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(line).replace("&lt;b&gt;", "<b>"))
        line = re.sub(r"`([^`]+)`", r"<code>\1</code>", line)
        if line.startswith("- "):
            items.append(f"<li>{line[2:]}</li>")
            continue
        if items:
            out.append("<ul>" + "".join(items) + "</ul>")
            items = []
        if line.strip():
            out.append(f"<p>{line}</p>")
    if items:
        out.append("<ul>" + "".join(items) + "</ul>")
    return "".join(out)


def show_text(result):
    st.markdown(
        f'<div style="text-align:left;color:inherit;background:rgba(128,128,128,0.12);'
        "border:1px solid rgba(128,128,128,0.3);border-radius:8px;padding:12px "
        f'16px">{md_to_html(result["text"])}</div>',
        unsafe_allow_html=True,
    )
    caption = f"Text source: {result['source']} · {result['latency_ms']:,.1f} ms"
    if result["check"] and not result["check"]["ok"]:
        caption += " · LLM text rejected: " + "; ".join(result["check"]["problems"])
    st.caption(caption)


def show_chart(chart):
    try:
        st.altair_chart(chart, width="stretch")
    except TypeError:
        st.altair_chart(chart, use_container_width=True)


def days_text(days):
    return (
        f"{days[0]}–{days[1]}" if isinstance(days, (list, tuple)) and len(days) == 2 else str(days)
    )


def badge(label):
    color = DECISION_COLORS.get(label, "#555555")
    return (
        f'<span style="background:{color};color:white;padding:4px '
        f'12px;border-radius:6px;font-weight:700">{label}</span>'
    )


try:
    MAIN = load_main()
except FileNotFoundError:
    st.error(
        "No main model found. Run the notebooks 01 → 03c-train-paysim first (see "
        "README.md), then start the app with `uv run streamlit run app/app.py`."
    )
    st.stop()

with st.sidebar:
    st.title("🛡️ Fraud Detection PoC")
    use_llm = st.toggle(
        "Rewrite with a local LLM",
        value=False,
        help="Tries Ollama, then Hugging Face transformers. Falls back to "
        "templates. Every LLM text is checked against the facts.",
    )
    generator = choose_llm() if use_llm else None
    if generator is not None:
        if generator.backend == "template":
            st.warning(
                "The language model could not be used, so the templates are shown:  \n"
                + generator.note.strip().replace("\n", "  \n")
            )
            generator = None
        else:
            st.caption(f"LLM backend: **{generator.backend}** ({generator.model_name})")
    st.divider()
    OFFICIAL = f"{MAIN['name']} (official)"
    model_choice = st.selectbox(
        "Model for tab ①",
        [OFFICIAL] + available_candidates(),
        help="Comparison only: the weaker models are here on purpose, "
        "to show how much the choice of model matters. The "
        "official main model is the one in the Model Card, the "
        "monitoring and the About tab. "
        "Other models use their own threshold, chosen on the "
        "validation days with the same rule (maximum F1).",
    )
    st.divider()
    st.markdown(
        f"**Main model:** {MAIN['name']}  \n**Version:** {MAIN.get('version', '03c')}  \n"
        f"**Threshold:** {MAIN['threshold']:.4f}  \n**Features:** "
        f"{', '.join(MAIN['features'])}"
    )
    if ft.main_model_warning(MAIN):
        st.warning(ft.main_model_warning(MAIN))

tab_score, tab_monitor, tab_live, tab_about = st.tabs(
    ["① Score a transaction", "② Monitoring replay", "③ Live day", "④ About the model"]
)

with tab_score:
    st.subheader("Real-time path: one transaction → decision + reasons")
    examples = load_json("ps_explain_examples.json") or {}
    preset = st.selectbox("Start from", ["Custom"] + list(examples))
    base = (
        examples[preset]["transaction"]
        if preset in examples
        else {
            "amount": 250000.0,
            "oldbalanceOrg": 250000.0,
            "oldbalanceDest": 0.0,
            "hour": 2,
            "is_transfer": 1,
        }
    )
    if preset in examples:
        st.caption(f"True label of this test transaction: **{examples[preset]['true_label']}**")
    c1, c2, c3 = st.columns(3)
    tx_type = c1.radio(
        "Type",
        ["TRANSFER", "CASH_OUT"],
        index=0 if base.get("is_transfer", 1) >= 0.5 else 1,
        horizontal=True,
    )
    amount = c1.number_input(
        "Amount", min_value=0.0, value=float(base["amount"]), step=1000.0, format="%.2f"
    )
    old_org = c2.number_input(
        "Sender balance before",
        min_value=0.0,
        value=float(base["oldbalanceOrg"]),
        step=1000.0,
        format="%.2f",
    )
    old_dest = c2.number_input(
        "Receiver balance before",
        min_value=0.0,
        value=float(base.get("oldbalanceDest", 0.0)),
        step=1000.0,
        format="%.2f",
    )
    hour = c3.slider("Hour of day", 0, 23, int(base.get("hour", 12)))
    tx = {
        "amount": amount,
        "oldbalanceOrg": old_org,
        "oldbalanceDest": old_dest,
        "hour": hour,
        "is_transfer": 1 if tx_type == "TRANSFER" else 0,
    }
    if "newbalanceOrig" in MAIN["features"]:
        tx["newbalanceOrig"] = c3.number_input(
            "Sender balance after", min_value=0.0, value=max(0.0, old_org - amount), format="%.2f"
        )
    if "newbalanceDest" in MAIN["features"]:
        tx["newbalanceDest"] = c3.number_input(
            "Receiver balance after", min_value=0.0, value=old_dest + amount, format="%.2f"
        )
    st.caption(
        "Share of the sender's balance moved: "
        + ("sender balance is 0" if old_org == 0 else f"{amount / old_org:.1%}")
    )

    SCORER = dict(MAIN, official=True) if model_choice == OFFICIAL else load_candidate(model_choice)
    if not SCORER["official"]:
        st.warning(
            "**Comparison only — not the official model.** Scoring with "
            f"**{SCORER['name']}** ({SCORER['family']}; "
            f"reasons: {explain_method(SCORER)}), threshold "
            f"{SCORER['threshold']:.4f} (maximum F1 on the validation days; validation "
            f"PR-AUC {SCORER['val_pr_auc']:.4f}). "
            f"The Model Card, the monitoring and the About tab use **{MAIN['name']}**."
        )
    own = float(SCORER["threshold"])
    threshold = st.slider(
        "Review threshold",
        0.0,
        1.0,
        round(own, 3),
        0.001,
        format="%.3f",
        key=f"thr_{SCORER['name']}",
        help="The score at or above which a transaction goes to an analyst "
        "(REVIEW). The model's own threshold "
        "gives the best F1 on the validation days. Moving it only "
        "changes this tab.",
    )
    custom = abs(threshold - round(own, 3)) > 1e-9
    if custom:
        st.info(
            f"**Custom threshold {threshold:.3f}** (the model's own is {own:.4f}) — a "
            "what-if for this tab only. "
            "The Model Card and the monitoring keep the official threshold."
        )
    if (DATA_DIR / "ps_test.parquet").exists():
        with st.expander("What this threshold means on the test days (15–17)", expanded=custom):
            cols = {f"Model's threshold ({own:.4f})": threshold_impact(SCORER["name"], own)}
            if custom:
                cols[f"Your threshold ({threshold:.3f})"] = threshold_impact(
                    SCORER["name"], threshold
                )
            st.table(pd.DataFrame(cols))
            st.caption(
                "Lower threshold → more fraud caught, but more alerts for the analysts. "
                "Higher → fewer alerts, more fraud missed."
            )
    SCORER = dict(SCORER, threshold=threshold if custom else own)
    compare_all = st.checkbox(
        "Also score this transaction with every saved model",
        value=False,
        disabled=not available_candidates(),
        help="Loads each saved boosted-tree model once (a few seconds the first time).",
    )

    if st.button("Score and explain", type="primary"):
        result = ft.explain_transaction(tx, SCORER)
        facts = ft.alert_facts(tx, result)
        m1, m2, m3, m4 = st.columns(4)
        m1.markdown("Decision<br>" + badge(result["decision"]), unsafe_allow_html=True)
        m2.metric("Risk score", f"{result['score']:.4f}")
        m3.metric("Review threshold", f"{result['threshold']:.4f}")
        m4.metric("Score + explain", f"{result['latency_ms']:.1f} ms")
        left, right = st.columns([3, 2])
        with left:
            st.markdown("**Explanation**")
            show_text(ft.write_explanation("alert", facts, "en", generator))
        with right:
            rows = [
                {"reason": r["text"], "effect": r["direction"], "SHAP": round(r["contribution"], 3)}
                for r in result["reasons_up"] + result["reasons_down"]
            ]
            st.markdown("**Reasons (SHAP, log-odds)**")
            st.table(pd.DataFrame(rows).set_index("reason"))
        with st.expander("Facts sent to the explanation step (JSON)"):
            st.json(facts)
        if compare_all:
            rows = []
            for m in [
                dict(MAIN, official=True, family="Boosted trees", val_pr_auc=official_val_pr_auc())
            ] + [load_candidate(n) for n in available_candidates()]:
                r = ft.explain_transaction(tx, m)
                rows.append(
                    {
                        "model": m["name"] + (" (official)" if m["official"] else ""),
                        "family": m["family"],
                        "validation PR-AUC": f"{m['val_pr_auc']:.3f}" if "val_pr_auc" in m else "—",
                        "score": f"{r['score']:.4f}",
                        "threshold": f"{r['threshold']:.4f}",
                        "decision": r["decision"],
                        "top reason": r["reasons_up"][0]["text"] if r["reasons_up"] else "—",
                    }
                )
            st.markdown("**The same transaction, every saved model**")
            st.table(pd.DataFrame(rows).set_index("model"))
            if preset in examples:
                st.caption(
                    f"True label: **{examples[preset]['true_label']}**. Each model uses "
                    "its own threshold."
                )

with tab_monitor:
    st.subheader("Daily path: monitoring, retraining rules and reports (05-monitor-drift)")
    log, daily = load_csv("ps_monitoring_log.csv"), load_csv("ps_monitoring_daily.csv")
    config = load_json("ps_monitoring_config.json")
    if log is None or daily is None:
        st.info("Run 06_monitoring.ipynb first — its reports feed this tab.")
    else:
        c1, c2 = st.columns(2)
        scenario = c1.selectbox("Scenario", list(log["scenario"].unique()))
        strategy = c2.selectbox("Strategy", ["Drift-triggered", "Periodic", "Static"])
        d = daily[daily["scenario"] == scenario]
        st.markdown("**Daily recall (true labels) — all three strategies**")
        order = list(STRATEGY_COLORS)
        show_chart(
            alt.Chart(d[["day", "strategy", "recall"]])
            .mark_line(point=True)
            .encode(
                x=alt.X("day:O", title="Day", axis=alt.Axis(labelAngle=0)),
                y=alt.Y(
                    "recall:Q",
                    title="Recall",
                    axis=alt.Axis(format="%"),
                    scale=alt.Scale(domain=[0, 1.05]),
                ),
                color=alt.Color(
                    "strategy:N",
                    scale=alt.Scale(domain=order, range=list(STRATEGY_COLORS.values())),
                    legend=alt.Legend(orient="bottom", title=None),
                ),
                strokeDash=alt.StrokeDash(
                    "strategy:N",
                    scale=alt.Scale(domain=order, range=[[6, 4], [1, 0], [1, 0]]),
                    legend=None,
                ),
                tooltip=["day", "strategy", alt.Tooltip("recall:Q", format=".1%")],
            )
            .properties(height=260)
        )
        st.caption(
            "Static is dashed: where it equals Drift-triggered, the two lines lie on "
            "top of each other."
        )
        day_log = log[(log["scenario"] == scenario) & (log["strategy"] == strategy)].set_index(
            "day"
        )
        days = list(day_log.index)
        day = st.select_slider("Day", options=days, value=days[0])
        rec = day_log.loc[day].to_dict()
        rec["day"] = day
        left, right = st.columns([3, 2])
        with left:
            st.markdown(f"Day {day} · " + badge(rec["decision"]), unsafe_allow_html=True)
            show_text(
                ft.write_explanation("decision", ft.decision_facts(rec, config), "en", generator)
            )
        with right:
            st.markdown("**Signals of the day**")
            st.dataframe(
                pd.DataFrame(
                    {
                        "value": {
                            "Transactions": f"{int(rec['transactions']):,}",
                            "Volume vs normal": f"{rec['volume ratio']:.0%}",
                            "Alert rate": f"{rec['alert rate']:.2%}",
                            "Alert rate vs normal": f"{rec['alert rate ratio']:.1f}×",
                            "Largest PSI": f"{rec['max PSI']:.2f} ({rec['PSI feature']})",
                            "Delayed recall": "—"
                            if pd.isna(rec["delayed recall"])
                            else f"{rec['delayed recall']:.1%}",
                            "Automatic decisions held": "yes"
                            if str(rec.get("held", False)) == "True"
                            else "no",
                            "Model in use": rec["model in use"],
                        }
                    }
                )
            )
        st.markdown("**Decisions per day**")
        st.dataframe(day_log[["decision", "model in use", "reasons"]], height=300)
        st.markdown("**Scenario summary (Drift-triggered vs Static)**")
        show_text(
            ft.write_explanation(
                "scenario", ft.scenario_facts(log, daily, scenario), "en", generator
            )
        )

with tab_live:
    st.subheader("Live day: run one new day through the monitoring, now")
    cfg = load_json("ps_monitoring_config.json")
    if cfg is None or not (DATA_DIR / "ps_monitor.parquet").exists():
        st.info(
            "Run 02-features-time-split and 05-monitor-drift first: this tab needs the "
            "processed days and the monitoring settings."
        )
    else:
        st.caption(
            "The system knows the real days before the chosen day (it replays them with "
            "the rules of 05-monitor-drift to rebuild its "
            '"recent normal"). The chosen day arrives as a new feed, with the problem '
            "you add. Labels arrive 3 days late, "
            "as in 05-monitor-drift; the true outcome of the day is shown separately below."
        )
        c1, c2, c3 = st.columns([1, 1, 2])
        choices = [d for d in sorted(live_days()) if d >= 18] + [31]
        t = c1.selectbox(
            "Day",
            choices,
            index=choices.index(31) if 31 in choices else 0,
            help="Day 31 is the real PaySim day that 02-features-time-split left "
            "out (it contains almost only fraud).",
        )
        incident = c2.radio(
            "Add a problem",
            LIVE_INCIDENTS,
            help="Changes only this day; the earlier days stay real.",
        )
        value = None
        if incident == "Currency error":
            value = c3.slider("Amounts multiplied by", 1.5, 10.0, 3.75, 0.25)
        elif incident == "Data outage":
            value = c3.slider("Share of the day that arrives", 0.01, 1.0, 0.10, 0.01, format="%.2f")
        elif incident == "Partial drain":
            value = c3.slider(
                "Fraudsters move this share of the balance",
                0.30,
                0.99,
                (0.80, 0.95),
                0.01,
                format="%.2f",
            )
        if st.button("Run the day", type="primary"):
            source = day_31() if t == 31 else live_days().get(t)
            if source is None:
                st.error(
                    "Day 31 needs the PaySim data in data/raw/paysim.csv (the same file "
                    "02-features-time-split reads)."
                )
            else:
                day = inject(source, incident, value)
                rec, ref, alerts = run_live_day(t, day, cfg)
                left, right = st.columns([3, 2])
                with left:
                    st.markdown(f"Day {t} · " + badge(rec["decision"]), unsafe_allow_html=True)
                    show_text(
                        ft.write_explanation(
                            "decision", ft.decision_facts(rec, cfg), "en", generator
                        )
                    )
                with right:
                    st.markdown("**Signals of the day vs the recent normal**")
                    st.table(
                        pd.DataFrame(
                            {
                                "today": {
                                    "Transactions": f"{rec['transactions']:,}",
                                    "Median amount": f"{day['amount'].median():,.0f}",
                                    "Alert rate": f"{rec['alert rate']:.2%}",
                                    "Largest PSI": f"{rec['max PSI']:.2f} ({rec['PSI feature']})",
                                    "drain_ratio share of alert reasons": "—"
                                    if pd.isna(rec["drain share"])
                                    else f"{rec['drain share']:.0f}%",
                                },
                                "recent normal": {
                                    "Transactions": f"{ref['volume']:,.0f}",
                                    "Median amount": f"{ref['median_amount']:,.0f}",
                                    "Alert rate": f"{ref['alert_rate']:.2%}",
                                    "Largest PSI": "0 (by definition)",
                                    "drain_ratio share of alert reasons": (
                                        f"{cfg['reference']['drain_share']:.0f}% (model)"
                                    ),
                                },
                            }
                        )
                    )
                scored, outcome_alerts = day, alerts
                if rec["held"]:
                    scored = inject(source, "None", None)
                    outcome_alerts = alerts_of(scored)
                y = scored["isFraud"].to_numpy() == 1
                caught = outcome_alerts & y
                st.markdown(
                    "**The true outcome of the day** (in operation these labels arrive "
                    "3 days later)"
                    + (
                        " — after the data team fixes the feed and the held "
                        "transactions are re-scored"
                        if rec["held"]
                        else ""
                    )
                )
                m = st.columns(5)
                m[0].metric("Fraud cases", f"{y.sum():,}")
                m[1].metric("Caught", f"{caught.sum():,}")
                m[2].metric("Recall", f"{caught.sum() / max(1, y.sum()):.1%}")
                money = scored.loc[caught, "amount"].sum() / max(1, scored.loc[y, "amount"].sum())
                m[3].metric("Money caught", f"{money:.1%}")
                m[4].metric("False alarms", f"{(outcome_alerts & ~y).sum():,}")
                if rec["held"]:
                    yd = day["isFraud"].to_numpy() == 1
                    st.caption(
                        "As delivered (wrong amounts), the model would have caught "
                        f"{(alerts & yd).sum():,} of {yd.sum():,} fraud cases. "
                        "That is why the automatic decisions were held."
                    )
                ref_recall = cfg["reference"]["recall"]
                if rec["decision"] == "DATA CHECK":
                    st.caption(
                        "This day is quarantined: it is left out of the recent normal, "
                        "of every later performance check and of training."
                    )
                elif (
                    y.sum() >= cfg["MIN_LABELED_FRAUD"]
                    and caught.sum() / y.sum() < ref_recall - cfg["RECALL_DROP"]
                ):
                    st.warning(
                        f"When these labels arrive (day {t + cfg['LABEL_DELAY']}), "
                        f"recall {caught.sum() / y.sum():.0%} is more than "
                        f"{cfg['RECALL_DROP']:.0%} below the model's {ref_recall:.0%}: "
                        "the performance check will report "
                        "**PERFORMANCE DROP** and the Drift-triggered strategy will try "
                        "to retrain."
                    )
                elif y.sum() < cfg["MIN_LABELED_FRAUD"]:
                    st.caption(
                        f"Only {y.sum()} fraud cases: fewer than "
                        f"{cfg['MIN_LABELED_FRAUD']}, so on its own this day is too "
                        "small to judge performance."
                    )

with tab_about:
    st.subheader("The main model")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"**{MAIN['name']}** · feature set `{MAIN.get('feature_set')}` · trained "
            f"on days {days_text(MAIN.get('trained_on_days'))}"
        )
        st.markdown("**Test results (days 15–17)**")
        counts = {"Alerts", "TP", "FP", "FN", "TN"}

        def fmt(k, v):
            return f"{v:,.0f}" if k in counts else f"{v:.4f}"

        st.dataframe(
            pd.DataFrame(
                {"value": {k: fmt(k, v) for k, v in MAIN.get("test", {}).items() if pd.notna(v)}}
            ),
            height=420,
        )
    with c2:
        importance = load_csv("ps_shap_importance.csv")
        if importance is not None:
            importance = importance.rename(columns={importance.columns[0]: "feature"}).set_index(
                "feature"
            )
            col = "Fraud share (%)" if "Fraud share (%)" in importance.columns else "Fraud"
            shap = pd.DataFrame(
                {
                    "feature": [ft.FEATURE_LABELS.get(f, f) for f in importance.index],
                    "share": importance[col].round(1).values,
                }
            )
            st.markdown(
                "**What drives the model (share of the SHAP explanation for fraud, "
                "04-evaluate-explainability)**"
            )
            base = alt.Chart(shap).encode(
                y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
                x=alt.X(
                    "share:Q",
                    title="Share of the explanation for fraud (%)"
                    if col != "Fraud"
                    else "mean |SHAP|",
                ),
            )
            show_chart(
                (
                    base.mark_bar(color="#C44E52")
                    + base.mark_text(align="left", dx=4, color="#999999").encode(
                        text=alt.Text("share:Q", format=".1f")
                    )
                ).properties(height=280)
            )
    st.markdown("""
**How the system works**

| Path | Steps | Time |
|---|---|---|
| Real time | transaction → `drain_ratio` → model score → REVIEW / PASS → SHAP reasons → template text | a few ms |
| Analyst screen | template text → optional local-LLM rewrite → fact check → text | seconds |
| Daily | labels arrive 3 days late → data checks + drift + delayed performance → rules decide → note for the risk team → a human approves any new model | minutes |

GenAI explains; it never decides. Every LLM text is checked against the facts and replaced by the template if a number does not match.
""")  # noqa: E501 (Markdown table rows must stay on one line)
