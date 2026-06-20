import pytest
import pandas as pd
import numpy as np
import sys
sys.path.insert(0, ".")
from src.data.clean import (
    remove_duplicates, handle_missing,
    validate_class, clean_data
)


def test_remove_duplicates(sample_df):
    df = pd.concat([sample_df, sample_df.head(5)], ignore_index=True)
    result = remove_duplicates(df)
    assert len(result) == len(sample_df)


def test_handle_missing(sample_df):
    df = sample_df.copy()
    df.loc[0, "V1"] = np.nan
    df.loc[1, "Amount"] = np.nan
    result = handle_missing(df)
    assert result.isnull().sum().sum() == 0


def test_validate_class(sample_df):
    result = validate_class(sample_df)
    assert result["Class"].isin([0, 1]).all()
    assert result["Class"].dtype == int


def test_clean_data_shape(sample_df):
    result = clean_data(sample_df)
    assert result.isnull().sum().sum() == 0
    assert "Class" in result.columns
    assert result["Class"].isin([0, 1]).all()


def test_fraud_class_preserved(sample_df):
    result = clean_data(sample_df)
    assert result["Class"].sum() > 0
