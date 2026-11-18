"""Download, load and validate the datasets.

Run `uv run python -m fraud_detection.data` to download the credit card data into data/raw/.
Add `--dataset paysim` to download the PaySim data.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from fraud_detection.config import DEFAULT_CONFIG, load_config

DOWNLOAD_COMMAND = "uv run python -m fraud_detection.data"

# Credit card schema
FEATURE_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
TARGET_COLUMN = "Class"
EXPECTED_COLUMNS = [*FEATURE_COLUMNS, TARGET_COLUMN]

# PaySim schema (compact dtypes keep the 6.3M rows at ~1 GB in memory)
PAYSIM_TARGET = "isFraud"
PAYSIM_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    PAYSIM_TARGET,
    "isFlaggedFraud",
]
PAYSIM_DTYPES = {"type": "category", PAYSIM_TARGET: "int8", "isFlaggedFraud": "int8"}


def download_data(dataset: str, raw_path: str | Path) -> Path:
    """Download the Kaggle dataset and copy its CSV file to raw_path."""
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


def validate_data(
    df: pd.DataFrame,
    expected_columns: list[str] = EXPECTED_COLUMNS,
    target: str = TARGET_COLUMN,
) -> None:
    """Fail early if the data does not match the expected schema."""
    missing = set(expected_columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df[expected_columns].isna().any().any():
        raise ValueError("Dataset contains missing values")
    if not set(df[target].unique()) <= {0, 1}:
        raise ValueError(f"'{target}' must contain only 0 and 1")


def _require_file(path: Path, command: str) -> None:
    """Raise a helpful error if the dataset has not been downloaded yet."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Download it first with: {command}")


def load_data(path: str | Path) -> pd.DataFrame:
    """Load and validate the credit card dataset."""
    path = Path(path)
    _require_file(path, DOWNLOAD_COMMAND)
    df = pd.read_csv(path)
    validate_data(df)
    return df


def load_paysim(path: str | Path) -> pd.DataFrame:
    """Load and validate the PaySim dataset."""
    path = Path(path)
    _require_file(path, f"{DOWNLOAD_COMMAND} --dataset paysim")
    df = pd.read_csv(path, dtype=PAYSIM_DTYPES)
    validate_data(df, PAYSIM_COLUMNS, PAYSIM_TARGET)
    return df


# Config section and loader for each dataset
DATASETS = {
    "creditcard": ("data", load_data),
    "paysim": ("paysim_data", load_paysim),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a fraud detection dataset")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="path to the config file")
    parser.add_argument(
        "--dataset",
        choices=list(DATASETS),
        default="creditcard",
        help="dataset to download (default: creditcard)",
    )
    args = parser.parse_args()

    section, loader = DATASETS[args.dataset]
    data_cfg = load_config(args.config)[section]
    path = download_data(data_cfg["kaggle_dataset"], data_cfg["raw_path"])
    df = loader(path)
    fraud = int(df[data_cfg["target"]].sum())
    print(f"Rows: {len(df):,} | Frauds: {fraud:,} ({fraud / len(df):.3%})")


if __name__ == "__main__":
    main()
