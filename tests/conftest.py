import sys
from pathlib import Path
import pandas as pd
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture
def sample_df():
    """Small fraud dataframe for testing."""
    np.random.seed(42)
    n = 200
    n_fraud = 10
    v_cols = {f"V{i}": np.random.normal(0, 1, n) for i in range(1, 29)}
    df = pd.DataFrame({
        "Time":   np.random.uniform(0, 172800, n),
        "Amount": np.random.lognormal(3, 1.5, n).clip(0.01, 5000),
        **v_cols,
        "Class":  np.array([1]*n_fraud + [0]*(n-n_fraud)),
    })
    return df.sample(frac=1, random_state=42).reset_index(drop=True)
