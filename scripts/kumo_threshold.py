"""Pick the decision threshold for the demo API, using NVIDIA's hosted Kumo Tabular endpoint.

WBS 3.4. Same split and rule as the team's Kumo code (src/fraud_detection/kumo.py):
  1. split PaySim like the other models (80% train / 20% test), then 20% of train = validation
  2. context = real labeled rows from the training part (10% frauds, no SMOTE)
  3. score a validation sample and a test sample through the hosted API
  4. choose the threshold on VALIDATION only (best F1), then judge it once on TEST

Frauds and normal rows are sampled and weighted back to full size, so the API is called a few
dozen times, not millions. The numbers are estimates; use --frauds / --normals for more rows.

Setup: NVIDIA_API_KEY in .env (see .env.example). Run from the project root:
    uv run python scripts/kumo_threshold.py --quick     # tiny test run (about 4 API calls)
    uv run python scripts/kumo_threshold.py             # the real run (about 22 API calls)

Output: a table in the terminal and reports/results/paysim_kumo_api_threshold.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import kumo_api_test as api  # noqa: E402  (our API test script: payload builder + HTTP call)

from fraud_detection.config import load_config  # noqa: E402
from fraud_detection.data import load_paysim  # noqa: E402
from fraud_detection.features import prepare_data, split_data  # noqa: E402
from fraud_detection.kumo import build_context  # noqa: E402
from fraud_detection.metrics import best_f1_threshold, report  # noqa: E402


def weighted_sample(X, y, n_frauds, n_normals, seed):
    """Sample frauds and normals; weights scale the counts back to the full split."""
    rng = np.random.RandomState(seed)
    yv = y.to_numpy()
    frauds, normals = np.where(yv == 1)[0], np.where(yv == 0)[0]
    nf, nn = min(n_frauds, len(frauds)), min(n_normals, len(normals))
    idx = np.concatenate(
        [rng.choice(frauds, nf, replace=False), rng.choice(normals, nn, replace=False)]
    )
    rng.shuffle(idx)
    weights = np.where(yv[idx] == 1, len(frauds) / nf, len(normals) / nn)
    return X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True), weights


def to_rows(frame: pd.DataFrame, labels=None) -> list:
    """DataFrame -> list of rows in the API's column order (labels appended for the context)."""
    out = frame[api.FEATURES].astype(object).values.tolist()
    for i, r in enumerate(out):
        r[0], r[1] = int(r[0]), str(r[1])
        if labels is not None:
            r.append(str(int(labels[i])))
    return out


def fraud_probability(item: dict) -> float:
    """Read P(fraud) from one API prediction (handles the likely response shapes)."""
    p = item.get("probabilities")
    if isinstance(p, dict):
        for k in ("1", 1, "1.0"):
            if k in p:
                return float(p[k])
    elif isinstance(p, list) and p:
        if isinstance(p[0], dict):
            for e in p:
                if str(e.get("class", e.get("label", ""))).split(".")[0] == "1":
                    return float(e.get("probability", e.get("score")))
        elif len(p) == 2:
            return float(p[1])  # classes are ["0", "1"], so the second value is fraud
    raise SystemExit(f"Cannot find the fraud probability in this API item: {item}")


def score_rows(ctx_rows, X_query, api_key, url, batch, label):
    """Score X_query through the API in batches (same context every time)."""
    scores = np.zeros(len(X_query))
    n_batches = -(-len(X_query) // batch)
    for b in range(n_batches):
        part = X_query.iloc[b * batch : (b + 1) * batch]
        payload = api.build_payload(ctx_rows, to_rows(part))
        for attempt in range(6):
            try:
                result = api.call_api(payload, api_key, url)
                break
            except SystemExit as e:  # rate limit: wait and retry
                if "429" in str(e) and attempt < 5:
                    time.sleep(20 * (attempt + 1))
                    continue
                raise
        items = {str(it["id"]): it for it in result["predictions"]}
        for i in range(len(part)):
            scores[b * batch + i] = fraud_probability(items[f"q-{i}"])
        print(f"  {label}: batch {b + 1}/{n_batches} done", flush=True)
    return scores


def threshold_for_recall(y, score, w, target):
    """Highest threshold that still keeps recall at or above the target."""
    order = np.argsort(-score)
    y, w, s = np.asarray(y)[order], np.asarray(w)[order], np.asarray(score)[order]
    tp = np.cumsum(w * (y == 1))
    return float(s[np.searchsorted(tp / tp[-1], target)])


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Choose the decision threshold via the hosted Kumo API"
    )
    ap.add_argument("--context", type=int, default=5000, help="labeled context rows per request")
    ap.add_argument("--frauds", type=int, default=500, help="fraud rows per sample (val and test)")
    ap.add_argument(
        "--normals", type=int, default=5000, help="normal rows per sample (val and test)"
    )
    ap.add_argument("--batch", type=int, default=500, help="query rows per API request")
    ap.add_argument("--quick", action="store_true", help="tiny run to check that everything works")
    args = ap.parse_args()
    if args.quick:
        args.context, args.frauds, args.normals, args.batch = 1000, 50, 450, 500

    api_key = api.load_api_key()
    url = os.environ.get("KUMO_API_URL", api.DEFAULT_URL)

    cfg = load_config()
    seed = cfg.get("seed", 42)
    print("Loading PaySim (about 10-20 s) ...")
    df = load_paysim(cfg["paysim_data"]["raw_path"])
    X_train, X_test, y_train, y_test = prepare_data(df, cfg, "paysim")
    X_fit, X_val, y_fit, y_val = split_data(X_train, y_train, test_size=0.2, seed=seed)

    ctx_X, ctx_y = build_context(X_fit, y_fit, args.context, 0.10, seed=0)
    ctx_rows = to_rows(ctx_X, ctx_y.to_numpy())
    Xv, yv, wv = weighted_sample(X_val, y_val, args.frauds, args.normals, seed + 1)
    Xt, yt, wt = weighted_sample(X_test, y_test, args.frauds, args.normals, seed + 2)
    print(f"Context {len(ctx_rows)} rows; validation {len(Xv)} rows; test {len(Xt)} rows")

    sv = score_rows(ctx_rows, Xv, api_key, url, args.batch, "validation")
    st = score_rows(ctx_rows, Xt, api_key, url, args.batch, "test")

    thr_f1 = best_f1_threshold(yv, sv, wv)
    thr_r90 = threshold_for_recall(yv, sv, wv, 0.90)
    rows = {
        "test @ 0.5": report(yt, st, wt, 0.5),
        f"test @ best-F1 ({thr_f1:.3f})": report(yt, st, wt, thr_f1),
        f"test @ recall>=90% ({thr_r90:.3f})": report(yt, st, wt, thr_r90),
    }
    print("\nPaySim test set, scaled to the full test split (estimates from a sample):")
    print(
        f"{'rule':34} {'PR-AUC':>7} {'Prec':>6} {'Recall':>7} "
        f"{'F1':>6} {'Caught':>7} {'FalseAl':>8}"
    )
    for name, r in rows.items():
        print(
            f"{name:34} {r['PR_AUC']:7.3f} {r['Precision']:6.3f} {r['Recall']:7.3f} "
            f"{r['F1']:6.3f} {r['Frauds_caught']:7d} {r['False_alarms']:8d}"
        )
    print("\nThe threshold was chosen on validation only; the test rows were used once.")

    out = ROOT / "reports" / "results" / "paysim_kumo_api_threshold.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "settings": vars(args),
                "validation": {"best_f1_threshold": thr_f1, "recall90_threshold": thr_r90},
                "test": rows,
                "note": "Estimates from weighted samples of the real validation/test splits.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
