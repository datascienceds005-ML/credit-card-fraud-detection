"""Data cleaning for Credit Card Fraud dataset."""
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    if removed > 0:
        logger.info(f"Removed {removed} duplicates")
    return df


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill any missing values — fraud dataset rarely has nulls."""
    nulls = df.isnull().sum().sum()
    if nulls > 0:
        v_cols = [f"V{i}" for i in range(1, 29)]
        for col in v_cols:
            if col in df.columns:
                df[col] = df[col].fillna(0)
        if "Amount" in df.columns:
            df["Amount"] = df["Amount"].fillna(df["Amount"].median())
        if "Time" in df.columns:
            df["Time"] = df["Time"].fillna(df["Time"].median())
        logger.info(f"Filled {nulls} missing values")
    return df


def validate_class(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure Class is binary 0/1."""
    if "Class" in df.columns:
        df["Class"] = df["Class"].astype(int)
        assert df["Class"].isin([0, 1]).all(), "Class must be 0 or 1"
    return df


def clip_amount(df: pd.DataFrame) -> pd.DataFrame:
    """Clip extreme Amount outliers at 99.9th percentile."""
    if "Amount" in df.columns:
        cap = df["Amount"].quantile(0.999)
        df["Amount"] = df["Amount"].clip(upper=cap)
    return df


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    m = df.isnull().sum()
    pct = m / len(df) * 100
    return pd.DataFrame({
        "Count": m, "Pct": pct.round(3)
    }).query("Count > 0").sort_values("Pct", ascending=False)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Run complete cleaning pipeline."""
    df = df.copy()
    df = remove_duplicates(df)
    df = handle_missing(df)
    df = validate_class(df)
    df = clip_amount(df)
    logger.info(f"Cleaned. Shape: {df.shape}. Nulls: {df.isnull().sum().sum()}")
    return df
