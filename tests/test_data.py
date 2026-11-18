import pytest

from fraud_detection.data import (
    PAYSIM_COLUMNS,
    PAYSIM_TARGET,
    download_data,
    load_data,
    load_paysim,
    validate_data,
)

# ---------- Credit card ----------


def test_validate_accepts_good_data(fake_df):
    validate_data(fake_df)  # should not raise


def test_validate_rejects_missing_column(fake_df):
    with pytest.raises(ValueError, match="Missing columns"):
        validate_data(fake_df.drop(columns=["Amount"]))


def test_validate_rejects_missing_values(fake_df):
    fake_df.loc[0, "V1"] = None
    with pytest.raises(ValueError, match="missing values"):
        validate_data(fake_df)


def test_validate_rejects_bad_target(fake_df):
    fake_df.loc[0, "Class"] = 2
    with pytest.raises(ValueError, match="only 0 and 1"):
        validate_data(fake_df)


def test_load_data_reads_valid_csv(fake_df, tmp_path):
    path = tmp_path / "data.csv"
    fake_df.to_csv(path, index=False)
    df = load_data(path)
    assert df.shape == fake_df.shape


def test_load_data_missing_file_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Download it first"):
        load_data(tmp_path / "nope.csv")


def test_download_skips_when_file_exists(tmp_path):
    path = tmp_path / "creditcard.csv"
    path.write_text("already here")
    assert download_data("any/dataset", path) == path  # no Kaggle call


# ---------- PaySim ----------


def test_validate_accepts_paysim_schema(fake_paysim_df):
    validate_data(fake_paysim_df, PAYSIM_COLUMNS, PAYSIM_TARGET)  # should not raise


def test_validate_rejects_paysim_missing_column(fake_paysim_df):
    with pytest.raises(ValueError, match="Missing columns"):
        validate_data(fake_paysim_df.drop(columns=["amount"]), PAYSIM_COLUMNS, PAYSIM_TARGET)


def test_default_schema_rejects_paysim(fake_paysim_df):
    with pytest.raises(ValueError, match="Missing columns"):
        validate_data(fake_paysim_df)  # default schema is credit card


def test_load_paysim_uses_compact_dtypes(fake_paysim_df, tmp_path):
    path = tmp_path / "paysim.csv"
    fake_paysim_df.to_csv(path, index=False)
    df = load_paysim(path)
    assert df.shape == fake_paysim_df.shape
    assert df["type"].dtype == "category"
    assert df[PAYSIM_TARGET].dtype == "int8"


def test_load_paysim_missing_file_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="--dataset paysim"):
        load_paysim(tmp_path / "nope.csv")
