import pytest
import numpy as np
import sys
sys.path.insert(0, ".")
from src.data.clean import clean_data
from src.features.engineer import engineer_features
from src.models.train import (
    get_feature_cols, build_pipelines, compute_metrics,
    find_optimal_threshold
)


def test_get_feature_cols(sample_df):
    df = engineer_features(clean_data(sample_df))
    cols = get_feature_cols(df)
    assert "Class" not in cols
    assert "Amount" in cols
    assert "LogAmount" in cols


def test_build_pipeline_lr(sample_df):
    df = engineer_features(clean_data(sample_df))
    cols = get_feature_cols(df)
    pipes = build_pipelines(cols)
    pipe = pipes["LogisticRegression"]
    X = df[cols]
    y = df["Class"]
    pipe.fit(X, y)
    preds = pipe.predict(X)
    assert set(preds).issubset({0, 1})


def test_compute_metrics():
    y_true = np.array([1,0,1,0,1,0,0,1,0,0])
    y_pred = np.array([1,0,1,0,0,0,0,1,0,1])
    y_prob = np.array([0.9,0.1,0.8,0.2,0.4,0.1,0.1,0.85,0.15,0.6])
    m = compute_metrics(y_true, y_pred, y_prob)
    assert 0 <= m["Recall"] <= 1
    assert 0 <= m["PR_AUC"] <= 1
    assert "TP" in m and "FN" in m


def test_optimal_threshold():
    y_true = np.array([1,0,1,0,1,0,0,0,1,0])
    y_prob = np.array([0.9,0.1,0.8,0.2,0.7,0.1,0.1,0.3,0.85,0.05])
    thresh = find_optimal_threshold(y_true, y_prob)
    assert 0 < thresh < 1
