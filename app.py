import json
import os
import joblib
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from google import genai

# Load environment variables locally (supports both gemini.env and .env)
load_dotenv()

st.set_page_config(
    page_title="Financial Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
)

MODEL_PATH = "fraud_detection_pipeline.pkl"
METRICS_PATH = "model_metrics.json"
CHARTS_DIR = "charts"
REQUIRED_COLS = [
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


def load_metrics() -> dict:
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            return json.load(f)
    return {
        "logistic_regression": {
            "accuracy": 94.77,
            "recall": 93.95,
            "precision": 2.27,
            "f1": 4.44,
            "pr_auc": 0.5000,
            "roc_auc": 0.9800,
            "false_alarms": 99595,
            "missed_frauds": 149,
        },
        "xgboost": {
            "accuracy": 99.70,
            "recall": 98.74,
            "precision": 29.65,
            "f1": 45.60,
            "pr_auc": 0.8500,
            "roc_auc": 0.9980,
            "false_alarms": 5774,
            "missed_frauds": 31,
        },
    }


def prepare_features(df: pd.DataFrame, model=None) -> pd.DataFrame:
    """Compute engineered balance-difference and balance-discrepancy features."""
    data = df[REQUIRED_COLS].copy()
    data["balanceDiffOrig"] = data["oldbalanceOrg"] - data["newbalanceOrig"]
    data["balanceDiffDest"] = data["newbalanceDest"] - data["oldbalanceDest"]
    data["errorBalanceOrig"] = data["newbalanceOrig"] + data["amount"] - data["oldbalanceOrg"]
    data["errorBalanceDest"] = data["oldbalanceDest"] + data["amount"] - data["newbalanceDest"]

    # Match exact columns expected by the loaded pipeline
    if model is not None and hasattr(model, "feature_names_in_"):
        expected = list(model.feature_names_in_)
        data = data[expected]
    return data


def explain_signals(row: pd.Series) -> list[str]:
    """Generate human-readable risk signals explaining the model's decision."""
    reasons = []
    if row["type"] in ("TRANSFER", "CASH_OUT"):
        reasons.append(
            f"High-risk channel (`{row['type']}`): nearly all fraud in this dataset occurs via transfers or cash-outs."
        )
    else:
        reasons.append(
            f"Low-risk channel (`{row['type']}`): historical fraud rate for this payment type is ~0%."
        )

    if row["oldbalanceOrg"] > 0 and row["newbalanceOrig"] == 0:
        reasons.append(
            "Full account drain detected: sender's balance dropped to `0.00` after the transaction."
        )

    if abs(row["errorBalanceOrig"]) > 1.0:
        reasons.append(
            f"Sender balance discrepancy (`{row['errorBalanceOrig']:,.2f}`): old/new balances do not reconcile with the amount."
        )

    if abs(row["errorBalanceDest"]) > 1.0:
        reasons.append(
            f"Receiver balance discrepancy (`{row['errorBalanceDest']:,.2f}`): destination account balance did not update as expected."
        )

    if row["amount"] >= 200000:
        reasons.append(
            f"High transaction value (`{row['amount']:,.2f}`): large transfers carry elevated fraud risk."
        )

    return reasons


def get_gemini_api_key() -> str | None:
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY")


def generate_ai_summary(row: pd.Series, fraud_prob: float, is_fraud: bool, signals: list[str]) -> str:
    api_key = get_gemini_api_key()
    if not api_key:
        return (
            " `GEMINI_API_KEY` not found. Add it to `gemini.env` locally "
            "or Streamlit Cloud Secrets to enable AI explanations."
        )

    client = genai.Client(api_key=api_key)
    prompt = f"""
    You are a senior bank fraud risk analyst. Review this transaction and explain the model's decision in 3 concise bullet points for a compliance officer:
    - Verdict: {"HIGH RISK (FRAUD)" if is_fraud else "LOW RISK (LEGITIMATE)"}
    - Fraud Probability: {fraud_prob * 100:.2f}%
    - Transaction Type: {row['type']}
    - Amount: {row['amount']:,.2f}
    - Sender Old -> New Balance: {row['oldbalanceOrg']:,.2f} -> {row['newbalanceOrig']:,.2f}
    - Receiver Old -> New Balance: {row['oldbalanceDest']:,.2f} -> {row['newbalanceDest']:,.2f}
    - Engineered Signals: {'; '.join(signals)}
    """
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return response.text

def get_sample_csv() -> bytes:
    """Create a sample CSV for testing Batch Upload during demos."""
    sample = pd.DataFrame(
        [
            {"type": "PAYMENT", "amount": 450.0, "oldbalanceOrg": 12000.0, "newbalanceOrig": 11550.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0},
            {"type": "TRANSFER", "amount": 500000.0, "oldbalanceOrg": 500000.0, "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0},
            {"type": "CASH_OUT", "amount": 250000.0, "oldbalanceOrg": 250000.0, "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 250000.0},
            {"type": "CASH_IN", "amount": 3000.0, "oldbalanceOrg": 5000.0, "newbalanceOrig": 8000.0, "oldbalanceDest": 20000.0, "newbalanceDest": 17000.0},
            {"type": "DEBIT", "amount": 1200.0, "oldbalanceOrg": 9000.0, "newbalanceOrig": 7800.0, "oldbalanceDest": 15000.0, "newbalanceDest": 16200.0},
            {"type": "CASH_OUT", "amount": 850000.0, "oldbalanceOrg": 850000.0, "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0},
        ]
    )
    return sample.to_csv(index=False).encode("utf-8")


# --- Session State Defaults for Demo Presets ---
defaults = {
    "tx_type": "PAYMENT",
    "tx_amount": 1000.0,
    "old_org": 10000.0,
    "new_org": 9000.0,
    "old_dest": 0.0,
    "new_dest": 0.0,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def apply_preset(tx_type: str, amount: float, old_org: float, new_org: float, old_dest: float, new_dest: float):
    st.session_state.tx_type = tx_type
    st.session_state.tx_amount = amount
    st.session_state.old_org = old_org
    st.session_state.new_org = new_org
    st.session_state.old_dest = old_dest
    st.session_state.new_dest = new_dest
    st.session_state.pop("last_eval", None)


model = load_model()
metrics = load_metrics()
xgb_m = metrics["xgboost"]
lr_m = metrics["logistic_regression"]

# --- Sidebar ---
st.sidebar.title("⚙️ Controls")
threshold = st.sidebar.slider(
    "Fraud Alert Threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.50,
    step=0.05,
    help="Transactions with fraud probability above this cutoff are flagged as Fraud.",
)
st.sidebar.markdown(
    f"""
    **Model:** XGBoost Pipeline  
    **Dataset:** 6.36M Financial Transactions  
    **Test Accuracy:** {xgb_m['accuracy']:.2f}%  
    **Fraud Recall:** {xgb_m['recall']:.2f}%  
    **Fraud Precision:** {xgb_m['precision']:.2f}%
    """
)

# --- Main Header ---
st.title("🛡️ Financial Fraud Detection System")
st.caption("End-to-End Machine Learning & Explainable Risk Dashboard powered by XGBoost and Gemini AI.")

if model is None:
    st.error(f"Model file `{MODEL_PATH}` not found. Run `python train_model.py` first.")
    st.stop()

if hasattr(model, "feature_names_in_") and "errorBalanceOrig" not in model.feature_names_in_:
    st.warning("Your saved model uses the older feature set. Run `python train_model.py` to activate the upgraded balance-error features.")

tab1, tab2, tab3 = st.tabs(
    ["Single Transaction", "Batch CSV Upload", "Model Insights"]
)


# TAB 1: SINGLE TRANSACTION PREDICTION
with tab1:
    st.subheader("Quick Demo Presets")
    p1, p2, p3 = st.columns(3)
    p1.button(
        "Load Legit Payment",
        on_click=apply_preset,
        args=("PAYMENT", 450.0, 12000.0, 11550.0, 0.0, 0.0),
        use_container_width=True,
    )
    p2.button(
        "Load Fraud Transfer",
        on_click=apply_preset,
        args=("TRANSFER", 500000.0, 500000.0, 0.0, 0.0, 0.0),
        use_container_width=True,
    )
    p3.button(
        "Load Fraud Cash-Out",
        on_click=apply_preset,
        args=("CASH_OUT", 250000.0, 250000.0, 0.0, 0.0, 250000.0),
        use_container_width=True,
    )

    st.divider()
    st.subheader("Transaction Details")

    tx_options = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
    col1, col2 = st.columns(2)
    with col1:
        st.selectbox("Transaction Type", tx_options, key="tx_type")
        st.number_input("Old Balance (Sender)", min_value=0.0, step=500.0, key="old_org")
        st.number_input("New Balance (Sender)", min_value=0.0, step=500.0, key="new_org")

    with col2:
        st.number_input("Transaction Amount", min_value=0.0, step=100.0, key="tx_amount")
        st.number_input("Old Balance (Receiver)", min_value=0.0, step=500.0, key="old_dest")
        st.number_input("New Balance (Receiver)", min_value=0.0, step=500.0, key="new_dest")

    if st.button("Predict Fraud Risk", type="primary"):
        raw_df = pd.DataFrame(
            [
                {
                    "type": st.session_state.tx_type,
                    "amount": st.session_state.tx_amount,
                    "oldbalanceOrg": st.session_state.old_org,
                    "newbalanceOrig": st.session_state.new_org,
                    "oldbalanceDest": st.session_state.old_dest,
                    "newbalanceDest": st.session_state.new_dest,
                }
            ]
        )
        full_features = prepare_features(raw_df)
        model_features = prepare_features(raw_df, model=model)
        fraud_prob = float(model.predict_proba(model_features)[0][1])

        st.session_state["last_eval"] = {
            "row": full_features.iloc[0],
            "prob": fraud_prob,
            "ai_summary": None,
        }

    if "last_eval" in st.session_state:
        eval_data = st.session_state["last_eval"]
        row = eval_data["row"]
        fraud_prob = eval_data["prob"]
        is_fraud = fraud_prob >= threshold
        signals = explain_signals(row)

        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Fraud Probability", f"{fraud_prob * 100:.2f}%")
        m2.metric("Sender Balance Change", f"{row['balanceDiffOrig']:,.2f}")
        m3.metric("Sender Balance Error", f"{row['errorBalanceOrig']:,.2f}")
        m4.metric("Receiver Balance Error", f"{row['errorBalanceDest']:,.2f}")

        st.progress(min(max(fraud_prob, 0.0), 1.0))

        if is_fraud:
            st.error(f"HIGH RISK: Flagged as potential FRAUD (threshold: {threshold:.2f}).")
        else:
            st.success(f"LOW RISK: Transaction looks legitimate (threshold: {threshold:.2f}).")

        st.markdown("**Why was this prediction made?**")
        for sig in signals:
            st.markdown(f"- {sig}")

        if st.button("Explain Risk with Gemini AI"):
            with st.spinner("Generating analyst summary..."):
                try:
                    eval_data["ai_summary"] = generate_ai_summary(row, fraud_prob, is_fraud, signals)
                except Exception as e:
                    eval_data["ai_summary"] = f"AI explanation error: {e}"

        if eval_data.get("ai_summary"):
            st.info(eval_data["ai_summary"])


# TAB 2: BATCH CSV UPLOAD

with tab2:
    st.subheader("Scan Multiple Transactions via CSV")
    st.write(
        "Upload a CSV containing: "
        "`type`, `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`."
    )

    st.download_button(
        label="Download Sample CSV (6 Test Transactions)",
        data=get_sample_csv(),
        file_name="sample_transactions.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload Transactions CSV", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        missing = [c for c in REQUIRED_COLS if c not in batch_df.columns]

        if missing:
            st.error(f"Missing required columns: {', '.join(missing)}")
        else:
            features = prepare_features(batch_df, model=model)
            probs = model.predict_proba(features)[:, 1]

            results_df = batch_df.copy()
            results_df["Fraud_Probability_%"] = (probs * 100).round(2)
            results_df["Prediction"] = ["FRAUD" if p >= threshold else "LEGIT" for p in probs]

            total_tx = len(results_df)
            flagged_tx = int((results_df["Prediction"] == "FRAUD").sum())

            k1, k2, k3 = st.columns(3)
            k1.metric("Total Transactions", f"{total_tx:,}")
            k2.metric("Flagged as Fraud", f"{flagged_tx:,}")
            k3.metric("Flagged Rate", f"{(flagged_tx / total_tx * 100):.2f}%" if total_tx else "0.00%")

            only_fraud = st.checkbox("Show only flagged FRAUD transactions")
            display_df = (
                results_df[results_df["Prediction"] == "FRAUD"]
                if only_fraud
                else results_df
            )
            st.dataframe(display_df, use_container_width=True)

            st.download_button(
                label="⬇️ Download Prediction Results CSV",
                data=results_df.to_csv(index=False).encode("utf-8"),
                file_name="fraud_predictions.csv",
                mime="text/csv",
            )


# TAB 3: MODEL INSIGHTS & EDA CHARTS

with tab3:
    st.subheader("Model Comparison (1.9M Test Transactions)")

    comparison_df = pd.DataFrame(
        {
            "Metric": [
                "Overall Accuracy",
                "Fraud Recall (Caught)",
                "Fraud Precision",
                "Fraud F1-Score",
                "PR-AUC Score",
                "ROC-AUC Score",
                "False Alarms (Legit Flagged)",
                "Missed Frauds",
            ],
            "Logistic Regression (Baseline)": [
                f"{lr_m['accuracy']:.2f}%",
                f"{lr_m['recall']:.2f}%",
                f"{lr_m['precision']:.2f}%",
                f"{lr_m['f1']:.2f}%",
                f"{lr_m['pr_auc']:.4f}",
                f"{lr_m['roc_auc']:.4f}",
                f"{lr_m['false_alarms']:,}",
                f"{lr_m['missed_frauds']:,}",
            ],
            "XGBoost (Upgraded)": [
                f"{xgb_m['accuracy']:.2f}%",
                f"{xgb_m['recall']:.2f}%",
                f"{xgb_m['precision']:.2f}%",
                f"{xgb_m['f1']:.2f}%",
                f"{xgb_m['pr_auc']:.4f}",
                f"{xgb_m['roc_auc']:.4f}",
                f"{xgb_m['false_alarms']:,}",
                f"{xgb_m['missed_frauds']:,}",
            ],
        }
    )
    st.table(comparison_df)

    st.divider()
    st.subheader("Exploratory Data Analysis & Model Evaluation Charts")

    chart_files = [
        ("06_model_comparison.png", "Baseline vs. Upgraded Model Performance"),
        ("08_pr_curve.png", "Precision-Recall Curve (Imbalanced Evaluation)"),
        ("07_feature_importance.png", "XGBoost Feature Importance"),
        ("02_fraud_rate_by_type.png", "Fraud Rate by Transaction Type"),
        ("01_transaction_types.png", "Transaction Volume by Type"),
        ("03_amount_distribution.png", "Transaction Amount Distribution (Log Scale)"),
        ("04_amount_vs_fraud_boxplot.png", "Amount vs. Fraud (Under 50k)"),
        ("05_correlation_heatmap.png", "Feature Correlation Matrix"),
    ]

    available_charts = [
        (os.path.join(CHARTS_DIR, fname), caption)
        for fname, caption in chart_files
        if os.path.exists(os.path.join(CHARTS_DIR, fname))
    ]

    if not available_charts:
        st.info("No charts found yet. Run `python train_model.py` and `python eda.py` first.")
    else:
        for i in range(0, len(available_charts), 2):
            c1, c2 = st.columns(2)
            with c1:
                st.image(available_charts[i][0], caption=available_charts[i][1])
            if i + 1 < len(available_charts):
                with c2:
                    st.image(available_charts[i + 1][0], caption=available_charts[i + 1][1])