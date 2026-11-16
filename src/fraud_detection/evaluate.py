"""Evaluate the model on the test set."""

import pandas as pd


def evaluate(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Return the evaluation metrics (PR-AUC, precision, recall)."""
    raise NotImplementedError("To be added after EDA")
