"""
Feature engineering for Credit Card Fraud detection.
Creates domain-meaningful features to improve fraud detection.
"""
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


def add_log_amount(df: pd.DataFrame) -> pd.DataFrame:
    """
    Log(Amount+1) — normalises heavily skewed transaction amounts.
    Fraud often involves unusual amounts — log scale makes patterns clearer.
    """
    if "Amount" in df.columns:
        df["LogAmount"] = np.log1p(df["Amount"])
    return df


def add_amount_bins(df: pd.DataFrame) -> pd.DataFrame:
    """
    Amount buckets: Micro/Small/Medium/Large/VeryLarge.
    Fraud patterns differ by amount range.
    """
    if "Amount" in df.columns:
        df["AmountBin"] = pd.cut(
            df["Amount"],
            bins=[-0.01, 1, 10, 100, 1000, 999999],
            labels=["Micro","Small","Medium","Large","VeryLarge"]
        ).astype(str)
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract hour-of-day and day from Time (seconds since start).
    Fraud peaks at night when monitoring is reduced.
    """
    if "Time" in df.columns:
        df["Hour"] = (df["Time"] // 3600 % 24).astype(int)
        df["Day"]  = (df["Time"] // 86400).astype(int)
    return df


def add_is_night(df: pd.DataFrame) -> pd.DataFrame:
    """
    Night transaction flag (11PM–5AM).
    Fraudsters prefer off-hours when victims are asleep.
    """
    if "Hour" in df.columns:
        df["IsNight"] = df["Hour"].apply(
            lambda h: 1 if (h >= 23 or h <= 5) else 0
        )
    return df


def add_amount_zscore(df: pd.DataFrame) -> pd.DataFrame:
    """
    Z-score of Amount — how unusual is this transaction amount?
    Very high z-score = suspicious amount.
    """
    if "Amount" in df.columns:
        mean = df["Amount"].mean()
        std  = df["Amount"].std()
        df["AmountZScore"] = ((df["Amount"] - mean) / (std + 1e-8)).round(4)
    return df


def add_v_interaction(df: pd.DataFrame) -> pd.DataFrame:
    """
    Key PCA feature interactions known to correlate with fraud.
    V14, V4, V11 are top fraud indicators in real dataset.
    """
    if all(f"V{i}" in df.columns for i in [4, 11, 14]):
        df["V14_V4_interaction"]  = (df["V14"] * df["V4"]).round(6)
        df["V14_V11_interaction"] = (df["V14"] * df["V11"]).round(6)
    return df


def add_high_risk_flag(df: pd.DataFrame) -> pd.DataFrame:
    """
    High-risk transaction: large amount + night time.
    Combined risk factor for rule-based pre-screening.
    """
    if "Amount" in df.columns and "IsNight" in df.columns:
        threshold = df["Amount"].quantile(0.75)
        df["HighRiskFlag"] = (
            (df["Amount"] > threshold) & (df["IsNight"] == 1)
        ).astype(int)
    return df


def add_v14_risk(df: pd.DataFrame) -> pd.DataFrame:
    """
    V14 is the single most important fraud feature in real data.
    Very negative V14 = high fraud risk.
    """
    if "V14" in df.columns:
        df["V14Risk"] = (df["V14"] < -5).astype(int)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run complete feature engineering pipeline."""
    df = df.copy()
    df = add_log_amount(df)
    df = add_amount_bins(df)
    df = add_time_features(df)
    df = add_is_night(df)
    df = add_amount_zscore(df)
    df = add_v_interaction(df)
    df = add_high_risk_flag(df)
    df = add_v14_risk(df)
    added = ["LogAmount","AmountBin","Hour","Day","IsNight",
             "AmountZScore","V14_V4_interaction","V14_V11_interaction",
             "HighRiskFlag","V14Risk"]
    logger.info(f"Features added: {[c for c in added if c in df.columns]}")
    return df
