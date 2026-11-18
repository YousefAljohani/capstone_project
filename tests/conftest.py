"""Shared test fixtures.

Tests use small FAKE datasets with the same columns as the real ones,
so they run in seconds and work on GitHub without downloading anything.
"""

import numpy as np
import pandas as pd
import pytest

from fraud_detection.data import FEATURE_COLUMNS, PAYSIM_COLUMNS, PAYSIM_TARGET, TARGET_COLUMN


@pytest.fixture
def fake_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(100, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    df[TARGET_COLUMN] = [0] * 95 + [1] * 5
    return df


@pytest.fixture
def fake_paysim_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 100
    df = pd.DataFrame(rng.uniform(0, 10_000, size=(n, len(PAYSIM_COLUMNS))), columns=PAYSIM_COLUMNS)
    df["step"] = rng.integers(1, 744, n)
    df["type"] = rng.choice(["PAYMENT", "TRANSFER", "CASH_OUT"], n)
    df["nameOrig"] = [f"C{i}" for i in range(n)]
    df["nameDest"] = [f"M{i}" for i in range(n)]
    df[PAYSIM_TARGET] = [0] * 95 + [1] * 5
    df["isFlaggedFraud"] = 0
    return df
