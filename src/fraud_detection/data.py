"""Download, load and validate the dataset.

Run `uv run python -m fraud_detection.data` to download the data into data/raw/.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from fraud_detection.config import DEFAULT_CONFIG, load_config

FEATURE_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
TARGET_COLUMN = "Class"
EXPECTED_COLUMNS = [*FEATURE_COLUMNS, TARGET_COLUMN]


def download_data(dataset: str, raw_path: str | Path) -> Path:
    """Download the Kaggle dataset and copy creditcard.csv to raw_path."""
    raw_path = Path(raw_path)
    if raw_path.exists():
        print(f"Data already exists: {raw_path}")
        return raw_path

    import kagglehub

    cache_dir = Path(kagglehub.dataset_download(dataset))
    csv_files = list(cache_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV found in downloaded dataset at {cache_dir}")

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(csv_files[0], raw_path)
    print(f"Saved dataset to {raw_path}")
    return raw_path


def validate_data(df: pd.DataFrame) -> None:
    """Fail early if the data does not look like the expected dataset."""
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df[EXPECTED_COLUMNS].isna().any().any():
        raise ValueError("Dataset contains missing values")
    if not set(df[TARGET_COLUMN].unique()) <= {0, 1}:
        raise ValueError(f"'{TARGET_COLUMN}' must contain only 0 and 1")


def load_data(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download it first with: uv run python -m fraud_detection.data"
        )
    df = pd.read_csv(path)
    validate_data(df)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the credit card fraud dataset")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()

    cfg = load_config(args.config)
    path = download_data(cfg["data"]["kaggle_dataset"], cfg["data"]["raw_path"])
    df = load_data(path)
    fraud = int(df[TARGET_COLUMN].sum())
    print(f"Rows: {len(df):,} | Frauds: {fraud:,} ({fraud / len(df):.3%})")


if __name__ == "__main__":
    main()
