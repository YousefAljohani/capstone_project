"""Threshold-based fraud metrics, with optional sample weights.

Weights let us score a sample (all frauds + some normal rows) and scale the counts
back to the full set. For the final test set use weights of 1.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def best_f1_threshold(y_true, score, weights=None) -> float:
    """Threshold with the best F1. Choose it on validation data, never on the test set."""
    p, r, th = precision_recall_curve(y_true, score, sample_weight=weights)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(th[np.argmax(f1)])


def report(y_true, score, weights=None, threshold: float | None = None) -> dict:
    """PR-AUC, precision, recall, F1, frauds caught and false alarms at one threshold."""
    y = np.asarray(y_true)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    score = np.asarray(score)
    if threshold is None:
        threshold = best_f1_threshold(y, score, w)
    flagged = score >= threshold
    tp = w[flagged & (y == 1)].sum()
    fp = w[flagged & (y == 0)].sum()
    fn = w[~flagged & (y == 1)].sum()
    precision = tp / max(tp + fp, 1e-12)
    recall = tp / max(tp + fn, 1e-12)
    return {
        "PR_AUC": round(float(average_precision_score(y, score, sample_weight=w)), 4),
        "Precision": round(float(precision), 4),
        "Recall": round(float(recall), 4),
        "F1": round(float(2 * precision * recall / max(precision + recall, 1e-12)), 4),
        "Frauds_caught": int(round(tp)),
        "False_alarms": int(round(fp)),
        "threshold": float(threshold),
    }


def false_alarms_at_recall(y_true, score, weights=None, target: float = 0.99) -> int:
    """False alarms needed to reach a target recall (threshold-free, comparable across models)."""
    y = np.asarray(y_true)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    order = np.argsort(-np.asarray(score))
    y, w = y[order], w[order]
    tp = np.cumsum(w * (y == 1))
    fp = np.cumsum(w * (y == 0))
    return int(round(fp[np.searchsorted(tp / tp[-1], target)]))


def evaluate_scores(y_test, proba, threshold: float = 0.5) -> dict:
    """Same metrics (same keys) as `fraud_detection.evaluate.evaluate`, from probabilities.

    Kumo has no `predict_proba`, so it cannot use `evaluate`. This copy keeps `evaluate.py`
    untouched; a test checks that both give identical numbers.
    """
    y_test = np.asarray(y_test)
    proba = np.asarray(proba)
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
        "baseline_pr_auc": float(np.mean(y_test)),
    }
