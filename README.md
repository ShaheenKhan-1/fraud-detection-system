# 🛡️ Financial Fraud Detection System

An end-to-end Machine Learning web application that detects fraudulent financial transactions across a **6.36-million-row** dataset using **XGBoost**, **Scikit-Learn**, **Streamlit**, and **Gemini AI**.

![Python](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Pipeline-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Classifier-1E88E5)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Gemini AI](https://img.shields.io/badge/Gemini-3.5%20Flash%20Lite-8E75B2?logo=googlegemini&logoColor=white)

---

## Overview

Financial transaction datasets suffer from extreme class imbalance—fraud accounts for roughly **0.13%** (~8,213 out of 6.36 million rows) of total activity. Standard classifiers optimized for raw accuracy either miss fraudulent transfers or flood analysts with tens of thousands of false alarms.

This project solves that problem through an end-to-end ML pipeline:
1. **Automated Data Ingestion & Memory Optimization:** Fetches the Kaggle mobile-money dataset via `kagglehub` and downcasts numeric columns to `float32`/`int8` for fast local training.
2. **Domain-Specific Feature Engineering:** Extracts balance deltas and ledger accounting discrepancies that expose account-draining behavior.
3. **Cost-Sensitive Gradient Boosting:** Trains an `XGBClassifier` weighted via `scale_pos_weight` inside a `scikit-learn` `ColumnTransformer` pipeline, benchmarked against a balanced Logistic Regression baseline.
4. **Explainable Interactive Dashboard:** Serves live predictions, batch CSV scanning, adjustable risk thresholds, deterministic signal breakdowns, and AI compliance summaries in Streamlit.

---

## Key Features

- **Single Transaction Risk Analyzer:** Real-time fraud probability scoring with an adjustable sidebar alert threshold (`0.05` – `0.95`) and one-click demo presets (*Legitimate Payment*, *Fraudulent Transfer*, *Fraudulent Cash-Out*).
- **Dual-Layer Explainability:**
  - *Rule & Feature Breakdown:* Automatically highlights high-risk channels (`TRANSFER` / `CASH_OUT`), full account drains, and sender/receiver ledger mismatches.
  - *AI Analyst Summary:* Optional on-demand compliance report powered by `gemini-3.5-flash-lite` via the `google-genai` SDK.
- **Batch CSV Scanner:** Upload multi-transaction CSV files (or download a built-in sample CSV) to score transactions in bulk, filter flagged alerts, and export annotated results.
- **Model Insights & EDA Gallery:** Displays live test metrics (`model_metrics.json`) alongside 8 high-resolution visualizations covering transaction distributions, correlation heatmaps, feature importance, and Precision-Recall curves.

---

## Feature Engineering

Alongside raw transaction attributes (`type`, `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`), the pipeline computes four domain features:

| Engineered Feature | Formula | Fraud Signal Captured |
| :--- | :--- | :--- |
| **`balanceDiffOrig`** | `oldbalanceOrg - newbalanceOrig` | Captures sudden full-balance account drains on the sender side. |
| **`balanceDiffDest`** | `newbalanceDest - oldbalanceDest` | Tracks whether funds actually settled in the destination account. |
| **`errorBalanceOrig`** | `newbalanceOrig + amount - oldbalanceOrg` | Flags sender ledger discrepancies where balances fail to reconcile with the transaction amount. |
| **`errorBalanceDest`** | `oldbalanceDest + amount - newbalanceDest` | Flags receiver ledger discrepancies common in intercepted or synthetic cash-outs. |

---

## Model Evaluation Strategy

Because non-fraudulent transactions make up **99.87%** of the dataset, raw accuracy alone is misleading. Both models are evaluated on a stratified 30% holdout test set (~1.91 million transactions) using **Precision**, **Recall**, **F1-Score**, **ROC-AUC**, and **PR-AUC** (Precision-Recall Area Under the Curve):

- **Baseline (`LogisticRegression` with `class_weight="balanced"`):** Captures ~94% of fraud cases but generates nearly 100,000 false positives due to linear decision boundaries.
- **Upgraded (`XGBClassifier` with `scale_pos_weight` + Balance-Error Features):** Learns non-linear interactions between transaction channel (`TRANSFER` / `CASH_OUT`), account-drain ratios, and ledger discrepancies—dramatically eliminating false alarms while maintaining ~99% fraud recall.

*(Exact run metrics are persisted automatically in `model_metrics.json` and rendered inside the app's **Model Insights** tab.)*

---

## Project Structure

```text
fraud-detection-project/
├── app.py                         # 3-tab Streamlit dashboard & Gemini AI integration
├── train_model.py                 # Data loader, feature engineering, training & evaluation
├── eda.py                         # Exploratory data analysis & chart generator
├── fraud_detection_pipeline.pkl   # Serialized Scikit-Learn + XGBoost pipeline
├── model_metrics.json             # Saved test metrics for baseline vs. upgraded model
├── charts/                        # High-resolution (300 DPI) EDA & evaluation PNGs
├── requirements.txt               # Python dependencies
├── .gitignore                     # Excludes datasets, caches, and .env secrets
└── README.md                      # Project documentation
```

---

## Local Setup & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Gemini API Key (Optional)
To enable the **Explain Risk with Gemini AI** button in Tab 1, create a `.env` file in the project root:
```env
GEMINI_API_KEY="your-google-ai-studio-api-key"
```

### 3. Train the Model & Generate Charts
```bash
python train_model.py
python eda.py
```

### 4. Launch the Streamlit App
```bash
streamlit run app.py
```

---

## Cloud Deployment (Streamlit Community Cloud)

1. Push this repository to GitHub (`.gitignore` automatically keeps `.env` and raw `.csv` files private).
2. Open [share.streamlit.io](https://share.streamlit.io), select your repository, and set **`app.py`** as the main file.
3. Under **Advanced settings**, choose **Python 3.12**, add your API key in **Secrets**:
   ```toml
   GEMINI_API_KEY = "your-google-ai-studio-api-key"
   ```
4. Click **Deploy**.