"""
Fraud detection model training.
Handles class imbalance with SMOTE.
Trains LR, RF, XGBoost, Balanced RF.
"""
import pandas as pd
import numpy as np
import joblib
import json
import os
import logging
from typing import Dict, Any

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    classification_report, confusion_matrix
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from imblearn.ensemble import BalancedRandomForestClassifier
    HAS_BRF = True
except ImportError:
    HAS_BRF = False

logger = logging.getLogger(__name__)


def get_feature_cols(df: pd.DataFrame, target: str = "Class") -> list:
    """Get numeric feature columns only."""
    drop_cols = [target, "AmountBin"]
    cols = [c for c in df.columns
            if c not in drop_cols
            and df[c].dtype in [np.float64, np.float32, np.int64, np.int32, int, float]]
    return cols


def build_pipelines(feature_cols) -> Dict[str, Any]:
    """Build all model pipelines with SMOTE."""
    pipelines = {}

    # Preprocessor steps
    pre_steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]

    pipelines["LogisticRegression"] = ImbPipeline([
        *pre_steps,
        ("smote", SMOTE(random_state=42, k_neighbors=3)),
        ("model", LogisticRegression(
            max_iter=1000, C=0.1,
            class_weight="balanced", random_state=42
        )),
    ])

    pipelines["RandomForest"] = ImbPipeline([
        *pre_steps,
        ("smote", SMOTE(random_state=42, k_neighbors=3)),
        ("model", RandomForestClassifier(
            n_estimators=200, max_depth=10,
            class_weight="balanced", random_state=42, n_jobs=-1
        )),
    ])

    pipelines["GradientBoosting"] = ImbPipeline([
        *pre_steps,
        ("smote", SMOTE(random_state=42, k_neighbors=3)),
        ("model", GradientBoostingClassifier(
            n_estimators=100, max_depth=4,
            learning_rate=0.1, random_state=42
        )),
    ])

    if HAS_XGB:
        pipelines["XGBoost"] = ImbPipeline([
            *pre_steps,
            ("smote", SMOTE(random_state=42, k_neighbors=3)),
            ("model", XGBClassifier(
                n_estimators=200, max_depth=4,
                learning_rate=0.05, scale_pos_weight=10,
                random_state=42, eval_metric="aucpr",
                verbosity=0,
            )),
        ])

    if HAS_BRF:
        pipelines["BalancedRandomForest"] = ImbPipeline([
            *pre_steps,
            ("model", BalancedRandomForestClassifier(
                n_estimators=200, random_state=42, n_jobs=-1
            )),
        ])

    return pipelines


def compute_metrics(y_true, y_pred, y_prob) -> Dict[str, float]:
    """Compute all fraud detection metrics."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "Accuracy":   round(accuracy_score(y_true, y_pred), 4),
        "Precision":  round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Recall":     round(recall_score(y_true, y_pred, zero_division=0), 4),
        "F1":         round(f1_score(y_true, y_pred, zero_division=0), 4),
        "ROC_AUC":    round(roc_auc_score(y_true, y_prob), 4),
        "PR_AUC":     round(average_precision_score(y_true, y_prob), 4),
        "TP": int(tp), "FP": int(fp),
        "TN": int(tn), "FN": int(fn),
    }


def find_optimal_threshold(y_true, y_prob,
                           fp_cost: float = 10,
                           fn_cost: float = 500) -> float:
    """
    Find threshold that minimises total cost.
    FN (missed fraud) costs much more than FP (false alarm).
    Default: FN=$500, FP=$10 investigation cost.
    """
    from sklearn.metrics import precision_recall_curve
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    best_threshold = 0.5
    best_cost = float("inf")
    for thresh in thresholds:
        y_pred_t = (y_prob >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred_t).ravel()
        cost = fp * fp_cost + fn * fn_cost
        if cost < best_cost:
            best_cost = cost
            best_threshold = thresh
    return round(float(best_threshold), 4)


def train_and_evaluate(df: pd.DataFrame) -> Dict[str, Any]:
    """Full training pipeline."""
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports/metrics", exist_ok=True)

    feature_cols = get_feature_cols(df)
    X = df[feature_cols]
    y = df["Class"]

    logger.info(f"Features: {len(feature_cols)}, Fraud rate: {y.mean()*100:.2f}%")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipelines = build_pipelines(feature_cols)
    results = {}
    best_prauc = 0
    best_name  = None
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, pipeline in pipelines.items():
        logger.info(f"Training {name}...")
        try:
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
            y_prob = pipeline.predict_proba(X_test)[:, 1]
            metrics = compute_metrics(y_test, y_pred, y_prob)

            # Optimal threshold
            opt_thresh = find_optimal_threshold(y_test.values, y_prob)
            y_pred_opt = (y_prob >= opt_thresh).astype(int)
            opt_metrics = compute_metrics(y_test, y_pred_opt, y_prob)
            metrics["OptimalThreshold"] = opt_thresh
            metrics["Opt_Recall"]    = opt_metrics["Recall"]
            metrics["Opt_Precision"] = opt_metrics["Precision"]
            metrics["Opt_F1"]        = opt_metrics["F1"]

            results[name] = metrics
            joblib.dump(pipeline, f"models/{name.lower()}.joblib")
            joblib.dump(y_prob,   f"models/{name.lower()}_probs.joblib")
            logger.info(f"{name}: PR-AUC={metrics['PR_AUC']:.4f}, Recall={metrics['Recall']:.4f}")

            if metrics["PR_AUC"] > best_prauc:
                best_prauc = metrics["PR_AUC"]
                best_name  = name

        except Exception as e:
            logger.error(f"{name} failed: {e}")

    if best_name:
        import shutil
        shutil.copy(f"models/{best_name.lower()}.joblib", "models/best_model.joblib")
        results["best_model"] = best_name

    # Save test data for SHAP
    joblib.dump((X_test, y_test), "models/test_data.joblib")

    with open("reports/metrics/results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "="*65)
    print("  FRAUD DETECTION RESULTS")
    print("="*65)
    for name, m in results.items():
        if name == "best_model":
            continue
        print(f"\n{name}:")
        for k, v in m.items():
            print(f"  {k:<20}: {v}")
    print(f"\n🏆 Best: {results.get('best_model','N/A')} (PR-AUC={best_prauc:.4f})")
    return results


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from src.data.load import load_data
    from src.data.clean import clean_data
    from src.features.engineer import engineer_features

    df = load_data()
    df = clean_data(df)
    df = engineer_features(df)
    train_and_evaluate(df)
