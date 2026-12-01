"""Evaluate a trained model: PR-AUC, precision, recall, F1 and the confusion matrix."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate(model, X_test: pd.DataFrame, y_test: pd.Series, threshold: float = 0.5) -> dict:
    """Return the evaluation metrics on data the model has never been tuned on.

    PR-AUC does not depend on the threshold. Precision, recall, F1 and the confusion matrix
    do: they use `threshold` (0.5 by default; the cost-based threshold comes in a later task).
    `baseline_pr_auc` is the score of a model that guesses at random (= the fraud rate).
    """
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(y_test, proba)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "baseline_pr_auc": float(y_test.mean()),
    }


def metrics_table(results: dict[str, dict]) -> pd.DataFrame:
    """One row per model, for printing or putting in the report."""
    columns = ["pr_auc", "precision", "recall", "f1", "roc_auc", "tp", "fp", "fn", "tn"]
    return pd.DataFrame({name: {c: m[c] for c in columns} for name, m in results.items()}).T


def save_json(data: dict, path: str | Path) -> Path:
    """Save a small results file (these are committed, so keep them tiny)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path
