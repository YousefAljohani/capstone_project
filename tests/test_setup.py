"""Setup checks. Run these first on a new machine: uv run pytest tests/test_setup.py -v"""

import importlib
import sys
from pathlib import Path

import pytest

from fraud_detection.config import load_config
from fraud_detection.data import EXPECTED_COLUMNS, TARGET_COLUMN, load_data

LIBRARIES = [
    "numpy",
    "pandas",
    "sklearn",
    "yaml",
    "joblib",
    "kagglehub",
    "matplotlib",
    "seaborn",
    "imblearn",
    "xgboost",
]


def test_python_version():
    assert sys.version_info >= (3, 12), f"Python 3.12+ is required, found {sys.version.split()[0]}"


@pytest.mark.parametrize("name", LIBRARIES)
def test_library_imports(name):
    importlib.import_module(name)


def test_config_loads():
    cfg = load_config()
    assert {"seed", "data"} <= cfg.keys()
    assert {"kaggle_dataset", "raw_path", "target"} <= cfg["data"].keys()


def test_all_dataset_paths_are_absolute():
    cfg = load_config()
    for section in ("data", "paysim_data"):
        assert Path(cfg[section]["raw_path"]).is_absolute()


def test_real_data_loads():
    path = Path(load_config()["data"]["raw_path"])
    if not path.exists():
        pytest.skip("Data not downloaded yet. Run: uv run python -m fraud_detection.data")

    df = load_data(path)
    assert list(df.columns) == EXPECTED_COLUMNS
    assert len(df) == 284_807
    assert int(df[TARGET_COLUMN].sum()) == 492
