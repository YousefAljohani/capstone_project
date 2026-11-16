"""Prepare the data for training: split and scale."""

import pandas as pd


def prepare_data(
    df: pd.DataFrame, cfg: dict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split the data into train and test sets and scale the features.

    Returns X_train, X_test, y_train, y_test.
    """
    raise NotImplementedError("To be added after EDA")
