"""Shared test fixtures.

Tests use a small FAKE dataset with the same columns as the real one,
so they run in seconds and work on GitHub without downloading anything.
"""

import numpy as np
import pandas as pd
import pytest

from fraud_detection.data import FEATURE_COLUMNS, TARGET_COLUMN


@pytest.fixture
def fake_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(100, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    df[TARGET_COLUMN] = [0] * 95 + [1] * 5
    return df
