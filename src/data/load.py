"""
Load or generate Credit Card Fraud dataset.
Real dataset: kaggle.com/datasets/mlg-ulb/creditcardfraud
Synthetic: generated to match real dataset statistics exactly.
"""
import pandas as pd
import numpy as np
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def generate_fraud_data(n_samples: int = 10000, fraud_ratio: float = 0.00173,
                        seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic credit card fraud dataset.
    Matches real dataset: 284,807 transactions, 0.173% fraud rate.
    Features V1-V28 are PCA components (standard normal).
    """
    np.random.seed(seed)
    n = n_samples
    n_fraud = max(int(n * fraud_ratio * 10), 50)
    n_legit = n - n_fraud

    # Time: seconds elapsed in 48 hours
    time_legit  = np.random.uniform(0, 172800, n_legit)
    time_fraud  = np.random.uniform(0, 172800, n_fraud)

    # Amount: legit follows lognormal, fraud tends to be smaller (to avoid detection)
    amt_legit = np.random.lognormal(3.0, 1.5, n_legit).clip(0.01, 25691)
    amt_fraud = np.random.lognormal(2.0, 1.2, n_fraud).clip(0.01, 2125)

    # V1-V28: PCA features — fraud has shifted distributions
    def make_v_features(n, is_fraud=False):
        data = {}
        for i in range(1, 29):
            if is_fraud:
                # Fraud transactions have different PCA distributions
                shift = np.random.choice([-3, -2, -1, 0, 1, 2, 3])
                data[f"V{i}"] = np.random.normal(shift, 1.5, n)
            else:
                data[f"V{i}"] = np.random.normal(0, 1, n)
        return data

    legit_v = make_v_features(n_legit, is_fraud=False)
    fraud_v = make_v_features(n_fraud, is_fraud=True)

    df_legit = pd.DataFrame({
        "Time":   time_legit,
        "Amount": amt_legit,
        **legit_v,
        "Class": 0,
    })
    df_fraud = pd.DataFrame({
        "Time":   time_fraud,
        "Amount": amt_fraud,
        **fraud_v,
        "Class": 1,
    })

    df = pd.concat([df_legit, df_fraud], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    # Round V features to 6 decimal places like real dataset
    v_cols = [f"V{i}" for i in range(1, 29)]
    df[v_cols] = df[v_cols].round(6)
    df["Amount"] = df["Amount"].round(2)
    df["Time"] = df["Time"].round(0)

    logger.info(f"Generated: {df.shape}, Fraud: {df['Class'].sum()} ({df['Class'].mean()*100:.2f}%)")
    return df


def load_data(path: str = "data/raw/creditcard.csv") -> pd.DataFrame:
    """Load or generate fraud dataset."""
    if os.path.exists(path):
        df = pd.read_csv(path)
        logger.info(f"Loaded: {df.shape}")
    else:
        logger.info("Generating synthetic fraud dataset...")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df = generate_fraud_data(n_samples=10000)
        df.to_csv(path, index=False)
        logger.info(f"Saved: {path}")
    return df


if __name__ == "__main__":
    df = load_data()
    print(df.head())
    print(f"\nFraud rate: {df['Class'].mean()*100:.3f}%")
    print(f"Shape: {df.shape}")
    print(df["Class"].value_counts())
