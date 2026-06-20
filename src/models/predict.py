"""Load model and predict fraud for new transactions."""
import pandas as pd
import numpy as np
import joblib
from pathlib import Path


RISK_THRESHOLDS = {"low": 0.30, "medium": 0.60, "high": 0.80}

FRAUD_ACTIONS = {
    "critical": [
        "🚨 BLOCK transaction immediately",
        "📞 Call customer for verification within 5 minutes",
        "🔒 Temporarily freeze card pending review",
        "📋 File fraud investigation report",
        "💬 Send SMS alert to cardholder",
    ],
    "high": [
        "⚠️ Flag for immediate manual review",
        "📧 Send verification email to cardholder",
        "🔍 Check transaction against recent history",
        "⏸️ Hold transaction for 15 minutes",
    ],
    "medium": [
        "👀 Monitor closely — add to watchlist",
        "📊 Compare with customer spending patterns",
        "💡 Request additional authentication",
    ],
    "low": [
        "✅ Transaction appears legitimate",
        "📈 Continue normal monitoring",
    ],
}


def load_model(name: str = "best"):
    paths = {
        "best": "models/best_model.joblib",
        "lr":   "models/logisticregression.joblib",
        "rf":   "models/randomforest.joblib",
        "gb":   "models/gradientboosting.joblib",
        "xgb":  "models/xgboost.joblib",
        "brf":  "models/balancedrandomforest.joblib",
    }
    path = paths.get(name, "models/best_model.joblib")
    if not Path(path).exists():
        raise FileNotFoundError(f"Model not found: {path}. Run train.py first.")
    return joblib.load(path)


def predict_fraud(features: dict, model_name: str = "best",
                  threshold: float = 0.5) -> dict:
    """Predict fraud probability for a single transaction."""
    model = load_model(model_name)
    df = pd.DataFrame([features])
    prob = float(model.predict_proba(df)[0][1])
    pred = int(prob >= threshold)

    if prob >= 0.80:
        risk = "critical"
        risk_label = "🚨 CRITICAL FRAUD RISK"
    elif prob >= 0.60:
        risk = "high"
        risk_label = "🔴 HIGH FRAUD RISK"
    elif prob >= 0.30:
        risk = "medium"
        risk_label = "🟡 MEDIUM FRAUD RISK"
    else:
        risk = "low"
        risk_label = "🟢 LOW RISK — LEGITIMATE"

    return {
        "is_fraud": pred,
        "fraud_probability": round(prob, 4),
        "fraud_probability_pct": f"{prob*100:.2f}%",
        "risk_level": risk,
        "risk_label": risk_label,
        "threshold_used": threshold,
        "actions": FRAUD_ACTIONS[risk],
    }


if __name__ == "__main__":
    import numpy as np
    # High-risk transaction
    sample = {"Time": 50000, "Amount": 1200.0, "LogAmount": np.log1p(1200),
              "Hour": 2, "Day": 0, "IsNight": 1, "AmountZScore": 3.5,
              "HighRiskFlag": 1, "V14Risk": 1,
              **{f"V{i}": np.random.normal(-2, 1) for i in range(1, 29)}}
    result = predict_fraud(sample)
    print(f"Risk: {result['risk_label']}")
    print(f"Probability: {result['fraud_probability_pct']}")
