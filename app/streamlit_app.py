"""Credit Card Fraud Detection Dashboard"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import joblib, json, os, sys
sys.path.insert(0, ".")

st.set_page_config(page_title="FraudGuard AI", page_icon="🛡️",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
#MainMenu{visibility:hidden;}footer{visibility:hidden;}header{visibility:hidden;}
.stApp{background:linear-gradient(135deg,#030712,#0f172a,#1e1b4b);min-height:100vh;}
.hero{background:linear-gradient(135deg,rgba(239,68,68,0.1),rgba(168,85,247,0.1));
    border:1px solid rgba(239,68,68,0.2);border-radius:20px;
    padding:2.5rem 3rem;margin-bottom:2rem;text-align:center;}
.hero-title{font-size:2.8rem;font-weight:700;
    background:linear-gradient(135deg,#ef4444,#a855f7,#3b82f6);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;
    background-clip:text;line-height:1.2;}
.hero-sub{color:rgba(255,255,255,0.5);font-size:1rem;margin-top:.5rem;}
.metric-card{background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);
    border-radius:16px;padding:1.5rem;text-align:center;transition:all .3s;}
.metric-card:hover{border-color:rgba(239,68,68,0.4);background:rgba(239,68,68,0.07);}
.metric-value{font-size:2rem;font-weight:700;color:#ef4444;line-height:1;}
.metric-label{font-size:.75rem;color:rgba(255,255,255,0.4);margin-top:.3rem;
    text-transform:uppercase;letter-spacing:.08em;}
.critical-card{background:linear-gradient(135deg,rgba(239,68,68,0.25),rgba(239,68,68,0.08));
    border:2px solid rgba(239,68,68,0.6);border-radius:20px;padding:2rem;text-align:center;}
.high-card{background:linear-gradient(135deg,rgba(249,115,22,0.2),rgba(249,115,22,0.05));
    border:2px solid rgba(249,115,22,0.5);border-radius:20px;padding:2rem;text-align:center;}
.medium-card{background:linear-gradient(135deg,rgba(245,158,11,0.2),rgba(245,158,11,0.05));
    border:2px solid rgba(245,158,11,0.5);border-radius:20px;padding:2rem;text-align:center;}
.low-card{background:linear-gradient(135deg,rgba(34,197,94,0.2),rgba(34,197,94,0.05));
    border:2px solid rgba(34,197,94,0.5);border-radius:20px;padding:2rem;text-align:center;}
.prob-critical{font-size:3.5rem;font-weight:700;color:#ef4444;line-height:1;}
.prob-high{font-size:3.5rem;font-weight:700;color:#f97316;line-height:1;}
.prob-medium{font-size:3.5rem;font-weight:700;color:#f59e0b;line-height:1;}
.prob-low{font-size:3.5rem;font-weight:700;color:#22c55e;line-height:1;}
.action-card{background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);
    border-radius:10px;padding:.75rem 1rem;margin-bottom:.5rem;
    color:rgba(255,255,255,0.8);font-size:.88rem;}
.section-hdr{font-size:1.3rem;font-weight:600;color:white;margin:1.5rem 0 1rem;
    padding-bottom:.4rem;border-bottom:2px solid rgba(239,68,68,0.3);}
[data-testid="stSidebar"]{background:rgba(3,7,18,0.98)!important;
    border-right:1px solid rgba(239,68,68,0.12)!important;}
.stButton>button{background:linear-gradient(135deg,#ef4444,#a855f7)!important;
    color:white!important;border:none!important;border-radius:12px!important;
    padding:.75rem 2rem!important;font-weight:600!important;
    width:100%!important;font-size:1rem!important;}
</style>
""", unsafe_allow_html=True)

PLOT_BG = dict(paper_bgcolor="rgba(0,0,0,0)",
               plot_bgcolor="rgba(255,255,255,0.02)",
               font=dict(family="Inter",color="rgba(255,255,255,0.75)",size=12),
               margin=dict(l=20,r=20,t=40,b=20))

@st.cache_resource
def load_model(name="best"):
    paths={"best":"models/best_model.joblib","rf":"models/randomforest.joblib",
           "gb":"models/gradientboosting.joblib","lr":"models/logisticregression.joblib",
           "xgb":"models/xgboost.joblib","brf":"models/balancedrandomforest.joblib"}
    p=paths.get(name,"models/best_model.joblib")
    return joblib.load(p) if os.path.exists(p) else None

@st.cache_data
def load_metrics():
    p="reports/metrics/results.json"
    return json.load(open(p)) if os.path.exists(p) else None

@st.cache_data
def load_raw():
    p="data/raw/creditcard.csv"
    return pd.read_csv(p) if os.path.exists(p) else None

# Sidebar
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:1rem 0 1.5rem;'>
        <div style='font-size:2.5rem;'>🛡️</div>
        <div style='color:white;font-weight:700;font-size:1.1rem;margin-top:.5rem;'>FraudGuard AI</div>
        <div style='color:rgba(255,255,255,0.4);font-size:.75rem;'>Credit Card Fraud Detection</div>
    </div>""", unsafe_allow_html=True)

    page = st.selectbox("Nav",[
        "🏠 Home","🔍 Analyze Transaction","📊 Data Explorer",
        "📈 Model Analytics","💡 SHAP Insights","ℹ️ About"
    ], label_visibility="collapsed")

    st.markdown("---")
    model_choice = st.radio("Model",["Best Model","Random Forest",
                                     "Gradient Boosting","Logistic Regression"],
                            label_visibility="collapsed")
    model_key = {"Best Model":"best","Random Forest":"rf",
                 "Gradient Boosting":"gb","Logistic Regression":"lr"}[model_choice]

    st.markdown("---")
    st.markdown("<div style='color:rgba(255,255,255,0.4);font-size:.72rem;text-transform:uppercase;letter-spacing:.08em;margin-bottom:.5rem;'>Detection Threshold</div>", unsafe_allow_html=True)
    threshold = st.slider("Threshold", 0.1, 0.9, 0.5, 0.05,
                          label_visibility="collapsed")
    st.markdown(f"<div style='color:rgba(255,255,255,0.5);font-size:.75rem;'>Higher = fewer false alarms<br>Lower = catch more fraud</div>", unsafe_allow_html=True)

    metrics = load_metrics()
    if metrics:
        best = metrics.get("best_model","RandomForest")
        m = metrics.get(best,{})
        st.markdown("---")
        st.markdown("<div style='color:rgba(255,255,255,0.4);font-size:.72rem;text-transform:uppercase;letter-spacing:.08em;margin-bottom:.75rem;'>Best Model Stats</div>", unsafe_allow_html=True)
        c1,c2=st.columns(2)
        c1.metric("PR-AUC", f"{m.get('PR_AUC',0):.3f}")
        c2.metric("Recall",  f"{m.get('Recall',0):.3f}")
        c1.metric("Prec.",   f"{m.get('Precision',0):.3f}")
        c2.metric("F1",      f"{m.get('F1',0):.3f}")

    st.markdown("---")
    st.markdown("""
    <div style='color:rgba(255,255,255,0.3);font-size:.7rem;text-align:center;line-height:1.7;'>
        Built by <strong style='color:rgba(255,255,255,0.6);'>Darsh Kumar</strong><br>
        B.Tech Data Science · XGBoost · SMOTE · SHAP
    </div>""", unsafe_allow_html=True)

# HOME
if page == "🏠 Home":
    st.markdown("""
    <div class='hero'>
        <div class='hero-title'>🛡️ FraudGuard AI</div>
        <div class='hero-sub'>
            Credit Card Fraud Detection · SMOTE Balancing · SHAP Explainability · Real-time Scoring<br>
            284,807 transactions · 0.17% fraud rate · Precision-Recall Optimized
        </div>
    </div>""", unsafe_allow_html=True)

    metrics = load_metrics()
    if metrics:
        best = metrics.get("best_model","RandomForest")
        m = metrics.get(best,{})
        st.markdown("<div class='section-hdr'>🏆 Best Model Performance</div>", unsafe_allow_html=True)
        cols=st.columns(5)
        for col,(k,lbl) in zip(cols,[
            ("PR_AUC","PR-AUC"),("ROC_AUC","ROC-AUC"),
            ("Recall","Recall"),("Precision","Precision"),("F1","F1 Score")
        ]):
            col.markdown(f"""<div class='metric-card'>
                <div class='metric-value'>{m.get(k,0):.3f}</div>
                <div class='metric-label'>{lbl}</div>
                <div style='color:rgba(255,255,255,0.3);font-size:.7rem;margin-top:2px;'>{best}</div>
            </div>""", unsafe_allow_html=True)

        # Confusion matrix
        tp=m.get("TP",0); fp=m.get("FP",0)
        tn=m.get("TN",0); fn=m.get("FN",0)
        st.markdown("<div class='section-hdr'>📊 Confusion Matrix</div>", unsafe_allow_html=True)
        fig_cm = go.Figure(go.Heatmap(
            z=[[tn,fp],[fn,tp]],
            x=["Predicted Legit","Predicted Fraud"],
            y=["Actual Legit","Actual Fraud"],
            colorscale=[[0,"#0f172a"],[0.5,"#7c3aed"],[1,"#ef4444"]],
            text=[[f"TN: {tn}",f"FP: {fp}"],[f"FN: {fn}",f"TP: {tp}"]],
            texttemplate="%{text}",textfont=dict(size=14,color="white"),
        ))
        fig_cm.update_layout(**PLOT_BG,height=280,
                             title=f"Confusion Matrix — {best}")
        st.plotly_chart(fig_cm,use_container_width=True)

        # Financial impact
        st.markdown("<div class='section-hdr'>💰 Financial Impact Analysis</div>", unsafe_allow_html=True)
        avg_fraud_amt = 120
        fn_cost = fn * avg_fraud_amt
        fp_cost = fp * 10
        total_cost = fn_cost + fp_cost
        c1,c2,c3,c4=st.columns(4)
        for col,(val,lbl,color) in zip([c1,c2,c3,c4],[
            (f"${fn_cost:,}","Fraud Losses (FN)","#ef4444"),
            (f"${fp_cost:,}","Investigation Cost (FP)","#f59e0b"),
            (f"${total_cost:,}","Total Cost","#a855f7"),
            (f"{tp}","Frauds Caught (TP)","#22c55e"),
        ]):
            col.markdown(f"""<div class='metric-card'>
                <div style='font-size:1.6rem;font-weight:700;color:{color};'>{val}</div>
                <div class='metric-label'>{lbl}</div>
            </div>""", unsafe_allow_html=True)
    else:
        st.warning("⚠️ Run `python src/models/train.py` first.")

    st.markdown("---")
    st.markdown("<div class='section-hdr'>⚙️ Engineered Features</div>", unsafe_allow_html=True)
    feats=[
        ("LogAmount","log(Amount+1)","Normalises skewed amounts"),
        ("Hour","Hour of day (0-23)","Fraud peaks at night"),
        ("IsNight","11PM–5AM flag","Off-hours = higher risk"),
        ("AmountZScore","Amount deviation","Unusual amounts = suspicious"),
        ("V14Risk","V14 < -5 flag","Top PCA fraud indicator"),
        ("HighRiskFlag","Large + night combo","Combined risk signal"),
        ("V14×V4","PCA interaction","Captures fraud patterns"),
        ("AmountBin","Micro/Small/Med/Large","Amount range risk tiers"),
    ]
    c1,c2=st.columns(2)
    for i,(name,desc,insight) in enumerate(feats):
        t=c1 if i%2==0 else c2
        t.markdown(f"""<div style='background:rgba(239,68,68,0.06);
            border:1px solid rgba(239,68,68,0.15);border-radius:10px;
            padding:.875rem 1rem;margin-bottom:.5rem;'>
            <span style='color:#f87171;font-weight:600;font-size:.85rem;'>{name}</span>
            <div style='color:rgba(255,255,255,0.5);font-size:.78rem;margin-top:2px;'>{desc}</div>
            <div style='color:#86efac;font-size:.72rem;margin-top:2px;'>💡 {insight}</div>
        </div>""", unsafe_allow_html=True)

# ANALYZE TRANSACTION
elif page == "🔍 Analyze Transaction":
    st.markdown("""
    <div class='hero' style='padding:1.75rem 2rem;margin-bottom:1.5rem;'>
        <div style='font-size:1.8rem;font-weight:700;color:white;'>🔍 Analyze Transaction</div>
        <div class='hero-sub'>Enter transaction details for instant fraud risk scoring</div>
    </div>""", unsafe_allow_html=True)

    model = load_model(model_key)
    if model is None:
        st.error("Model not found. Run `python src/models/train.py` first.")
        st.stop()

    st.markdown("<div class='section-hdr'>📋 Transaction Details</div>", unsafe_allow_html=True)

    col1,col2,col3=st.columns(3)
    amount  = col1.number_input("Transaction Amount ($)", 0.01, 30000.0, 150.0, 0.01)
    time_s  = col2.number_input("Time (seconds elapsed)", 0, 172800, 50000, 1000)
    hour    = int(time_s // 3600 % 24)
    col3.markdown(f"""<div style='background:rgba(255,255,255,0.04);
        border:1px solid rgba(255,255,255,0.08);border-radius:8px;
        padding:.875rem;margin-top:1.75rem;'>
        <div style='color:rgba(255,255,255,0.5);font-size:.72rem;text-transform:uppercase;'>Hour of Day</div>
        <div style='color:white;font-size:1.2rem;font-weight:600;'>{hour:02d}:00
        {"🌙 Night" if (hour>=23 or hour<=5) else "☀️ Day"}</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("<div class='section-hdr'>🔬 PCA Features (V1–V14)</div>", unsafe_allow_html=True)
    st.info("💡 In production these come from the bank's PCA pipeline. Use presets below or enter manually.")

    preset = st.selectbox("Transaction Profile",
                          ["Normal Transaction","Suspicious Transaction","High-Risk Fraud Pattern"])

    v_values = {}
    if preset == "Normal Transaction":
        for i in range(1,29): v_values[f"V{i}"] = round(np.random.normal(0,1),4)
    elif preset == "Suspicious Transaction":
        for i in range(1,29): v_values[f"V{i}"] = round(np.random.normal(-1,1.5),4)
        v_values["V14"] = -4.5
    else:
        for i in range(1,29): v_values[f"V{i}"] = round(np.random.normal(-2,2),4)
        v_values["V14"] = -8.0; v_values["V4"] = 3.0; v_values["V11"] = -4.0

    c1,c2,c3,c4=st.columns(4)
    cols_v=[c1,c2,c3,c4]
    v_inputs={}
    for idx in range(1,15):
        c=cols_v[(idx-1)%4]
        v_inputs[f"V{idx}"] = c.number_input(f"V{idx}", -20.0, 20.0,
                                              float(v_values[f"V{idx}"]), 0.1,
                                              format="%.2f")
    for idx in range(15,29):
        v_inputs[f"V{idx}"] = float(v_values[f"V{idx}"])

    if st.button("🔍  Analyze Transaction for Fraud", use_container_width=True):
        from src.features.engineer import engineer_features as ef
        raw_features = {
            "Time": float(time_s), "Amount": float(amount),
            **{k: float(v) for k,v in v_inputs.items()},
            **{f"V{i}": float(v_values[f"V{i}"]) for i in range(15,29)},
        }
        df_raw = pd.DataFrame([raw_features])
        df_eng = ef(df_raw)
        drop_c = ["Class","AmountBin"]
        feat_cols = [c for c in df_eng.columns if c not in drop_c
                     and df_eng[c].dtype in [np.float64,np.int64,float,int]]
        X = df_eng[feat_cols]

        prob = float(model.predict_proba(X)[0][1])
        pred = int(prob >= threshold)

        if prob >= 0.80:
            card="critical-card"; pcls="prob-critical"
            label="🚨 CRITICAL FRAUD RISK"; color="#ef4444"
            actions=["🚨 BLOCK immediately","📞 Call customer NOW",
                     "🔒 Freeze card","📋 File fraud report"]
        elif prob >= 0.60:
            card="high-card"; pcls="prob-high"
            label="🔴 HIGH FRAUD RISK"; color="#f97316"
            actions=["⚠️ Flag for review","📧 Send verification",
                     "⏸️ Hold 15 minutes"]
        elif prob >= 0.30:
            card="medium-card"; pcls="prob-medium"
            label="🟡 MEDIUM RISK"; color="#f59e0b"
            actions=["👀 Monitor closely","💡 Request extra auth"]
        else:
            card="low-card"; pcls="prob-low"
            label="🟢 LEGITIMATE"; color="#22c55e"
            actions=["✅ Approve transaction","📈 Normal monitoring"]

        c1,c2=st.columns([1,1])
        with c1:
            st.markdown(f"""<div class='{card}'>
                <div style='font-size:.85rem;color:rgba(255,255,255,0.5);
                    text-transform:uppercase;letter-spacing:.1em;margin-bottom:.5rem;'>
                    Fraud Probability</div>
                <div class='{pcls}'>{prob*100:.1f}%</div>
                <div style='color:rgba(255,255,255,0.5);font-weight:600;
                    font-size:1rem;margin-top:.75rem;'>{label}</div>
                <div style='color:rgba(255,255,255,0.35);font-size:.78rem;margin-top:.5rem;'>
                    ${amount:.2f} · Hour {hour:02d}:00 · Threshold: {threshold:.2f}
                </div>
            </div>""", unsafe_allow_html=True)

            fig_g=go.Figure(go.Indicator(
                mode="gauge+number",value=prob*100,
                number={"suffix":"%","font":{"size":28,"color":color}},
                title={"text":"Fraud Risk Score",
                       "font":{"size":13,"color":"rgba(255,255,255,0.6)"}},
                gauge={"axis":{"range":[0,100],"tickcolor":"rgba(255,255,255,0.3)"},
                       "bar":{"color":color,"thickness":.25},
                       "bgcolor":"rgba(255,255,255,0.03)","borderwidth":0,
                       "steps":[{"range":[0,30],"color":"rgba(34,197,94,0.12)"},
                                 {"range":[30,60],"color":"rgba(245,158,11,0.12)"},
                                 {"range":[60,80],"color":"rgba(249,115,22,0.12)"},
                                 {"range":[80,100],"color":"rgba(239,68,68,0.18)"}],
                       "threshold":{"line":{"color":"white","width":2},
                                    "value":threshold*100}}))
            fig_g.update_layout(paper_bgcolor="rgba(0,0,0,0)",height=210,
                                margin=dict(l=20,r=20,t=30,b=10),
                                font=dict(color="rgba(255,255,255,0.7)"))
            st.plotly_chart(fig_g,use_container_width=True)

        with c2:
            st.markdown("<div class='section-hdr' style='margin-top:0;'>⚡ Required Actions</div>",
                        unsafe_allow_html=True)
            for action in actions:
                st.markdown(f"<div class='action-card'>{action}</div>",
                            unsafe_allow_html=True)

            st.markdown("<div class='section-hdr'>📊 Risk Breakdown</div>",
                        unsafe_allow_html=True)
            risk_items=[
                ("Amount",f"${amount:.2f}",
                 "#ef4444" if amount>500 else "#f59e0b" if amount>100 else "#22c55e"),
                ("Time of Day",f"{hour:02d}:00 {'(Night)' if (hour>=23 or hour<=5) else '(Day)'}",
                 "#ef4444" if (hour>=23 or hour<=5) else "#22c55e"),
                ("V14 Value",f"{v_inputs.get('V14',0):.2f}",
                 "#ef4444" if v_inputs.get("V14",0)<-5 else "#22c55e"),
                ("Threshold",f"{threshold:.2f}",
                 "#f59e0b"),
            ]
            for rname,rval,rcolor in risk_items:
                st.markdown(f"""<div style='background:rgba(255,255,255,0.04);
                    border:1px solid rgba(255,255,255,0.08);border-radius:8px;
                    padding:.6rem 1rem;margin-bottom:.4rem;
                    display:flex;justify-content:space-between;'>
                    <span style='color:rgba(255,255,255,0.6);font-size:.85rem;'>{rname}</span>
                    <span style='color:{rcolor};font-weight:600;font-size:.85rem;'>{rval}</span>
                </div>""", unsafe_allow_html=True)

# DATA EXPLORER
elif page == "📊 Data Explorer":
    st.markdown("""
    <div class='hero' style='padding:1.75rem 2rem;margin-bottom:1.5rem;'>
        <div style='font-size:1.8rem;font-weight:700;color:white;'>📊 Data Explorer</div>
        <div class='hero-sub'>Explore fraud patterns in transaction data</div>
    </div>""", unsafe_allow_html=True)

    df=load_raw()
    if df is None:
        st.error("Dataset not found. Run `python src/data/load.py` first.")
        st.stop()

    fraud_rate=df["Class"].mean()*100
    c1,c2,c3,c4=st.columns(4)
    for col,(val,lbl) in zip([c1,c2,c3,c4],[
        (f"{len(df):,}","Transactions"),
        (f"{fraud_rate:.3f}%","Fraud Rate"),
        (f"${df['Amount'].mean():.2f}","Avg Amount"),
        (f"{df['Class'].sum():,}","Fraud Cases"),
    ]):
        col.markdown(f"""<div class='metric-card'>
            <div class='metric-value'>{val}</div>
            <div class='metric-label'>{lbl}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    tab1,tab2,tab3=st.tabs(["🔴 Fraud Analysis","💰 Amount Analysis","⏰ Time Analysis"])

    with tab1:
        c1,c2=st.columns(2)
        cls_counts=df["Class"].value_counts()
        fig_pie=go.Figure(go.Pie(
            labels=["Legitimate","Fraud"],
            values=[cls_counts.get(0,0),cls_counts.get(1,0)],
            hole=.6,marker=dict(colors=["#22c55e","#ef4444"]),
            textinfo="percent+label"))
        fig_pie.update_layout(**PLOT_BG,title="Class Distribution",height=320)
        c1.plotly_chart(fig_pie,use_container_width=True)

        fig_amt=go.Figure()
        fig_amt.add_trace(go.Box(y=df[df["Class"]==0]["Amount"],name="Legitimate",
                                  marker_color="#22c55e",boxpoints="outliers"))
        fig_amt.add_trace(go.Box(y=df[df["Class"]==1]["Amount"],name="Fraud",
                                  marker_color="#ef4444",boxpoints="outliers"))
        fig_amt.update_layout(**PLOT_BG,title="Amount: Fraud vs Legitimate",
                               yaxis_title="Amount ($)",height=320)
        c2.plotly_chart(fig_amt,use_container_width=True)

        # Imbalance explanation
        st.markdown(f"""
        <div style='background:rgba(239,68,68,0.08);border:1px solid rgba(239,68,68,0.2);
                    border-radius:12px;padding:1rem 1.5rem;margin-top:.5rem;'>
            <div style='color:#f87171;font-weight:600;margin-bottom:.4rem;'>⚠️ Class Imbalance Problem</div>
            <div style='color:rgba(255,255,255,0.65);font-size:.85rem;line-height:1.7;'>
                Only <strong>{fraud_rate:.3f}%</strong> of transactions are fraud.
                A naive model predicting "all legitimate" gets <strong>{100-fraud_rate:.2f}%</strong> accuracy
                but catches <strong>0 fraud cases</strong>. This is the <em>accuracy paradox</em>.<br>
                Solution: <strong>SMOTE</strong> oversampling + <strong>PR-AUC</strong> as primary metric.
            </div>
        </div>""", unsafe_allow_html=True)

    with tab2:
        fig_hist=go.Figure()
        fig_hist.add_trace(go.Histogram(
            x=df[df["Class"]==0]["Amount"],name="Legitimate",
            nbinsx=50,marker_color="#22c55e",opacity=.7))
        fig_hist.add_trace(go.Histogram(
            x=df[df["Class"]==1]["Amount"],name="Fraud",
            nbinsx=50,marker_color="#ef4444",opacity=.85))
        fig_hist.update_layout(**PLOT_BG,barmode="overlay",
                               title="Transaction Amount Distribution",
                               xaxis_title="Amount ($)",height=350)
        st.plotly_chart(fig_hist,use_container_width=True)

    with tab3:
        if "Time" in df.columns:
            df["Hour"]=((df["Time"]//3600)%24).astype(int)
            h_fraud=df[df["Class"]==1].groupby("Hour").size()
            h_legit=df[df["Class"]==0].groupby("Hour").size()
            fig_hr=go.Figure()
            fig_hr.add_trace(go.Bar(x=h_legit.index,y=h_legit.values,
                                     name="Legitimate",marker_color="#22c55e",opacity=.7))
            fig_hr.add_trace(go.Bar(x=h_fraud.index,y=h_fraud.values,
                                     name="Fraud",marker_color="#ef4444"))
            fig_hr.update_layout(**PLOT_BG,barmode="overlay",
                                  title="Transactions by Hour of Day",
                                  xaxis_title="Hour",height=350)
            st.plotly_chart(fig_hr,use_container_width=True)

# MODEL ANALYTICS
elif page == "📈 Model Analytics":
    st.markdown("""
    <div class='hero' style='padding:1.75rem 2rem;margin-bottom:1.5rem;'>
        <div style='font-size:1.8rem;font-weight:700;color:white;'>📈 Model Analytics</div>
        <div class='hero-sub'>Compare LR · RF · XGBoost · Balanced RF</div>
    </div>""", unsafe_allow_html=True)

    metrics=load_metrics()
    if metrics is None:
        st.error("No metrics. Run `python src/models/train.py` first.")
        st.stop()

    names=[k for k in metrics if k!="best_model"]
    keys=["PR_AUC","ROC_AUC","Recall","Precision","F1"]
    comp={"Model":names}
    for k in keys:
        comp[k]=[f"{metrics[n].get(k,0):.4f}" for n in names]
    comp["Opt Threshold"]=[f"{metrics[n].get('OptimalThreshold',0.5):.3f}" for n in names]
    st.dataframe(pd.DataFrame(comp),use_container_width=True,hide_index=True)

    colors=["#ef4444","#a855f7","#3b82f6","#22c55e","#f97316"]
    for metric in ["PR_AUC","Recall","F1"]:
        vals=[metrics.get(n,{}).get(metric,0) for n in names]
        fig=go.Figure(go.Bar(x=names,y=vals,
                             marker=dict(color=colors[:len(names)]),
                             text=[f"{v:.3f}" for v in vals],
                             textposition="outside",
                             textfont=dict(color="rgba(255,255,255,0.9)")))
        fig.update_layout(**PLOT_BG,title=f"{metric} Comparison",
                          yaxis=dict(**PLOT_BG.get("yaxis",{}),range=[0,1.08]),
                          height=300)
        st.plotly_chart(fig,use_container_width=True)

    best=metrics.get("best_model","N/A")
    opt_t=metrics.get(best,{}).get("OptimalThreshold",0.5)
    st.markdown(f"""
    <div style='background:rgba(34,197,94,0.1);border:1px solid rgba(34,197,94,0.3);
                border-radius:12px;padding:1rem 1.5rem;color:#86efac;margin-top:1rem;'>
        🏆 Best: <strong>{best}</strong> — selected by highest PR-AUC.<br>
        💡 Optimal threshold (cost-based): <strong>{opt_t}</strong>
        — balances fraud loss ($500/FN) vs investigation cost ($10/FP).
    </div>""", unsafe_allow_html=True)

# SHAP INSIGHTS
elif page == "💡 SHAP Insights":
    st.markdown("""
    <div class='hero' style='padding:1.75rem 2rem;margin-bottom:1.5rem;'>
        <div style='font-size:1.8rem;font-weight:700;color:white;'>💡 SHAP Insights</div>
        <div class='hero-sub'>Understand what drives fraud predictions</div>
    </div>""", unsafe_allow_html=True)

    model=load_model(model_key)
    df_raw=load_raw()
    if model is None or df_raw is None:
        st.error("Model or data not found.")
        st.stop()

    from src.data.clean import clean_data
    from src.features.engineer import engineer_features
    df_c=clean_data(df_raw)
    df_e=engineer_features(df_c)
    drop_c=["Class","AmountBin"]
    feat_cols=[c for c in df_e.columns if c not in drop_c
               and df_e[c].dtype in [np.float64,np.int64,float,int]]
    X=df_e[feat_cols].head(200)

    st.info("Computing SHAP values for 200 transactions...")
    try:
        import shap
        model_step=model.named_steps.get("model",None)
        if model_step is None:
            st.warning("Cannot extract model from pipeline for SHAP.")
            st.stop()
        pre_steps=[s for name,s in model.steps if name!="model" and name!="smote"]
        from sklearn.pipeline import Pipeline as SKPipe
        if pre_steps:
            pre_pipe=SKPipe([(n,s) for n,s in model.steps
                             if n not in ["model","smote"]])
            X_t=pre_pipe.transform(X)
        else:
            X_t=X.values

        explainer=shap.TreeExplainer(model_step) if hasattr(model_step,"estimators_") \
                  else shap.LinearExplainer(model_step,X_t)
        shap_values=explainer.shap_values(X_t)
        if isinstance(shap_values,list):
            shap_values=shap_values[1]

        mean_abs=np.abs(shap_values).mean(axis=0)
        feat_imp=pd.Series(mean_abs,index=feat_cols).sort_values(ascending=False).head(15)
        sorted_imp=feat_imp.sort_values()

        clean_names=[n.replace("_"," ") for n in sorted_imp.index]
        fig_bar=go.Figure(go.Bar(
            x=sorted_imp.values,y=clean_names,orientation="h",
            marker=dict(color=sorted_imp.values,
                       colorscale=[[0,"#1a0a0a"],[0.5,"#f97316"],[1,"#ef4444"]],
                       showscale=False),
            text=[f"{v:.4f}" for v in sorted_imp.values],
            textposition="outside",
            textfont=dict(color="rgba(255,255,255,0.8)",size=10),
        ))
        fig_bar.update_layout(**PLOT_BG,height=480,
                               title="Top 15 Features Driving Fraud Detection",
                               xaxis_title="Mean |SHAP Value|",
                               margin=dict(l=20,r=60,t=40,b=20))
        st.plotly_chart(fig_bar,use_container_width=True)

        st.markdown("<div class='section-hdr'>🎯 Key Fraud Signals</div>", unsafe_allow_html=True)
        insights=[
            ("V14","Most important PCA feature. Very negative V14 = high fraud probability in real dataset.","🔴"),
            ("LogAmount","Log-normalised amount. Unusual amounts relative to normal spending = suspicious.","🔴"),
            ("V4 / V11","Key PCA components. Extreme values indicate anomalous transaction patterns.","🟠"),
            ("IsNight","Night transactions (11PM–5AM) have higher fraud rate due to reduced monitoring.","🟡"),
            ("AmountZScore","Transactions far from customer's typical amount trigger higher fraud scores.","🟠"),
            ("Hour","Early morning hours show fraud spikes — attackers prefer victims asleep.","🟡"),
        ]
        c1,c2=st.columns(2)
        for i,(feat,desc,badge) in enumerate(insights):
            t=c1 if i%2==0 else c2
            t.markdown(f"""<div style='background:rgba(255,255,255,0.04);
                border:1px solid rgba(255,255,255,0.08);border-radius:12px;
                padding:1rem;margin-bottom:.75rem;'>
                <div style='display:flex;align-items:center;gap:.5rem;margin-bottom:.3rem;'>
                    <span>{badge}</span>
                    <span style='color:#f87171;font-weight:600;font-size:.85rem;'>{feat}</span>
                </div>
                <div style='color:rgba(255,255,255,0.6);font-size:.8rem;line-height:1.5;'>{desc}</div>
            </div>""", unsafe_allow_html=True)
    except Exception as e:
        st.warning(f"SHAP unavailable for this model type: {e}")
        st.info("SHAP works best with tree-based models. Select Random Forest or Gradient Boosting.")

# ABOUT
elif page == "ℹ️ About":
    st.markdown("""
    <div class='hero'>
        <div class='hero-title'>🛡️ FraudGuard AI</div>
        <div class='hero-sub'>Credit Card Fraud Detection · Darsh Kumar · B.Tech Data Science</div>
    </div>""", unsafe_allow_html=True)
    c1,c2=st.columns([2,1])
    c1.markdown("""
    <div style='background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.09);
                border-radius:12px;padding:1.5rem;'>
        <div style='color:#f87171;font-size:.8rem;font-weight:600;
                    text-transform:uppercase;letter-spacing:.06em;'>Project</div>
        <div style='color:rgba(255,255,255,0.7);font-size:.9rem;line-height:1.8;margin-top:.75rem;'>
            FraudGuard AI detects fraudulent credit card transactions using
            <strong style='color:#f87171;'>SMOTE</strong> to handle extreme class imbalance
            (0.17% fraud rate) and <strong style='color:#f87171;'>XGBoost</strong> optimised
            for <strong>PR-AUC</strong> rather than accuracy.
            SHAP explainability reveals exactly <em>why</em> each transaction is flagged.
        </div>
    </div>""", unsafe_allow_html=True)
    c2.markdown("""
    <div style='background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.09);
                border-radius:12px;padding:1.5rem;'>
        <div style='color:#f87171;font-size:.8rem;font-weight:600;
                    text-transform:uppercase;letter-spacing:.06em;'>Stack</div>
        <div style='margin-top:.75rem;'>""" +
    "".join([f"<div style='display:flex;align-items:center;gap:.5rem;margin-bottom:.45rem;'>"
             f"<div style='width:7px;height:7px;border-radius:50%;background:{c};'></div>"
             f"<span style='color:rgba(255,255,255,0.7);font-size:.83rem;'>{t}</span></div>"
             for t,c in [("Python 3.11 · pandas · numpy","#ef4444"),
                         ("scikit-learn · imbalanced-learn","#a855f7"),
                         ("XGBoost · SHAP","#3b82f6"),
                         ("SMOTE · BalancedRF","#22c55e"),
                         ("Streamlit · Plotly","#f97316"),
                         ("GitHub Actions · Docker","#f59e0b")]]) +
    "</div></div>", unsafe_allow_html=True)
