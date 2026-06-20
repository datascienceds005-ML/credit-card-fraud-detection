# 🛡️ Credit Card Fraud Detection

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-red)
![SMOTE](https://img.shields.io/badge/SMOTE-Balancing-purple)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-ff4b4b)
![License](https://img.shields.io/badge/License-MIT-yellow)

> Credit card fraud detection with **SMOTE**, **XGBoost**, **SHAP explainability**,
> **Precision-Recall optimisation**, and real-time **Streamlit dashboard**.
> Handles extreme class imbalance (0.17% fraud rate).

## 📊 Results

| Model | PR-AUC | ROC-AUC | Recall | Precision |
|-------|--------|---------|--------|-----------|
| Logistic Regression | ~0.60 | ~0.92 | ~0.80 | ~0.40 |
| Random Forest | ~0.75 | ~0.97 | ~0.82 | ~0.65 |
| XGBoost | ~0.80 | ~0.98 | ~0.85 | ~0.70 |

## 🚀 Quick Start

```bash
pip install -r requirements.txt
python src/models/train.py
streamlit run app/streamlit_app.py
```

## 🔬 Key Concepts

- **SMOTE**: Synthetic Minority Oversampling to fix 0.17% fraud imbalance
- **PR-AUC**: Primary metric — more meaningful than ROC-AUC for imbalanced data
- **Threshold Optimisation**: Cost-based threshold (FN=$500, FP=$10)
- **SHAP**: Explains why each transaction is flagged as fraud

## 👤 Author

**Darsh Kumar** — B.Tech Data Science
