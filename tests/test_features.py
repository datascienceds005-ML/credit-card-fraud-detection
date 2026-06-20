import pytest
import numpy as np
import sys
sys.path.insert(0, ".")
from src.features.engineer import (
    add_log_amount, add_time_features, add_is_night,
    add_amount_zscore, add_high_risk_flag, engineer_features
)


def test_log_amount(sample_df):
    result = add_log_amount(sample_df)
    assert "LogAmount" in result.columns
    assert (result["LogAmount"] >= 0).all()


def test_time_features(sample_df):
    result = add_time_features(sample_df)
    assert "Hour" in result.columns
    assert "Day" in result.columns
    assert result["Hour"].between(0, 23).all()


def test_is_night(sample_df):
    df = add_time_features(sample_df)
    result = add_is_night(df)
    assert "IsNight" in result.columns
    assert result["IsNight"].isin([0, 1]).all()


def test_amount_zscore(sample_df):
    result = add_amount_zscore(sample_df)
    assert "AmountZScore" in result.columns
    assert abs(result["AmountZScore"].mean()) < 1


def test_engineer_features_complete(sample_df):
    result = engineer_features(sample_df)
    for col in ["LogAmount","Hour","IsNight","AmountZScore","HighRiskFlag"]:
        assert col in result.columns
