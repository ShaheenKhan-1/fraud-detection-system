import json
import os
import joblib
import kagglehub
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

sns.set_theme(style="whitegrid")
CHARTS_DIR = "charts"
os.makedirs(CHARTS_DIR, exist_ok=True)


def load_dataset() -> pd.DataFrame:
    dataset_dir = kagglehub.dataset_download("amanalisiddiqui/fraud-detection-dataset")
    csv_files = [f for f in os.listdir(dataset_dir) if f.endswith(".csv")]
    if not csv_files:
        raise FileNotFoundError(f"No CSV file found in {dataset_dir}")

    csv_path = os.path.join(dataset_dir, csv_files[0])
    print(f"Loading dataset from: {csv_path}")

    dtypes = {
        "amount": "float32",
        "oldbalanceOrg": "float32",
        "newbalanceOrig": "float32",
        "oldbalanceDest": "float32",
        "newbalanceDest": "float32",
        "isFraud": "int8",
    }
    return pd.read_csv(csv_path, dtype=dtypes)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df["balanceDiffOrig"] = df["oldbalanceOrg"] - df["newbalanceOrig"]
    df["balanceDiffDest"] = df["newbalanceDest"] - df["oldbalanceDest"]
    df["errorBalanceOrig"] = df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
    df["errorBalanceDest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    return df


def make_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ],
        remainder="drop",
    )


def evaluate_model(y_true, y_pred, y_prob) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)) * 100, 2),
        "precision": round(float(precision_score(y_true, y_pred)) * 100, 2),
        "recall": round(float(recall_score(y_true, y_pred)) * 100, 2),
        "f1": round(float(f1_score(y_true, y_pred)) * 100, 2),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "false_alarms": int(fp),
        "missed_frauds": int(fn),
        "caught_frauds": int(tp),
    }


def save_model_charts(lr_metrics: dict, xgb_metrics: dict, y_test, lr_probs, xgb_probs, xgb_pipeline):
    labels = ["Accuracy", "Fraud Recall", "Fraud Precision", "Fraud F1-Score"]
    lr_vals = [lr_metrics["accuracy"], lr_metrics["recall"], lr_metrics["precision"], lr_metrics["f1"]]
    xgb_vals = [xgb_metrics["accuracy"], xgb_metrics["recall"], xgb_metrics["precision"], xgb_metrics["f1"]]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - width / 2, lr_vals, width, label="Logistic Regression (Baseline)", color="#90A4AE")
    b2 = ax.bar(x + width / 2, xgb_vals, width, label="XGBoost (Upgraded)", color="#1E88E5")

    ax.set_title("Model Performance Comparison (With Balance-Error Features)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 112)
    ax.legend()

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "06_model_comparison.png"), dpi=300)
    plt.close()

    prep = xgb_pipeline.named_steps["prep"]
    clf = xgb_pipeline.named_steps["clf"]
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in prep.get_feature_names_out()]
    imp_df = pd.DataFrame({"Feature": clean_names, "Importance": clf.feature_importances_}).sort_values(
        by="Importance", ascending=True
    )

    plt.figure(figsize=(9, 5.5))
    plt.barh(imp_df["Feature"], imp_df["Importance"], color="#26A69A")
    plt.title("XGBoost Feature Importance", fontsize=13, fontweight="bold")
    plt.xlabel("Relative Importance Score")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "07_feature_importance.png"), dpi=300)
    plt.close()

    lr_prec, lr_rec, _ = precision_recall_curve(y_test, lr_probs)
    xgb_prec, xgb_rec, _ = precision_recall_curve(y_test, xgb_probs)

    plt.figure(figsize=(8, 5.5))
    plt.plot(lr_rec, lr_prec, label=f"Logistic Regression (PR-AUC = {lr_metrics['pr_auc']:.4f})", color="#78909C", lw=2)
    plt.plot(xgb_rec, xgb_prec, label=f"XGBoost (PR-AUC = {xgb_metrics['pr_auc']:.4f})", color="#E53935", lw=2.5)
    plt.title("Precision-Recall Curve (Imbalanced Test Set)", fontsize=13, fontweight="bold")
    plt.xlabel("Recall (Frauds Caught)")
    plt.ylabel("Precision (Alert Accuracy)")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "08_pr_curve.png"), dpi=300)
    plt.close()


def main():
    df = load_dataset()
    df = add_engineered_features(df)

    categorical_cols = ["type"]
    numeric_cols = [
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "balanceDiffOrig",
        "balanceDiffDest",
        "errorBalanceOrig",
        "errorBalanceDest",
    ]

    X = df[categorical_cols + numeric_cols]
    y = df["isFraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )

    print("\nTraining Model 1: Logistic Regression...")
    lr_pipeline = Pipeline(
        steps=[
            ("prep", make_preprocessor(numeric_cols, categorical_cols)),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
        ]
    )
    lr_pipeline.fit(X_train, y_train)
    lr_preds = lr_pipeline.predict(X_test)
    lr_probs = lr_pipeline.predict_proba(X_test)[:, 1]
    lr_metrics = evaluate_model(y_test, lr_preds, lr_probs)

    print("\n=== Logistic Regression Results ===")
    print(classification_report(y_test, lr_preds, digits=4))

    print("\nTraining Model 2: XGBoost...")
    scale_weight = (y_train == 0).sum() / (y_train == 1).sum()

    xgb_pipeline = Pipeline(
        steps=[
            ("prep", make_preprocessor(numeric_cols, categorical_cols)),
            (
                "clf",
                XGBClassifier(
                    n_estimators=150,
                    max_depth=6,
                    learning_rate=0.1,
                    scale_pos_weight=scale_weight,
                    tree_method="hist",
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    xgb_pipeline.fit(X_train, y_train)
    xgb_preds = xgb_pipeline.predict(X_test)
    xgb_probs = xgb_pipeline.predict_proba(X_test)[:, 1]
    xgb_metrics = evaluate_model(y_test, xgb_preds, xgb_probs)

    print("\n=== XGBoost Results ===")
    print(classification_report(y_test, xgb_preds, digits=4))

    joblib.dump(xgb_pipeline, "fraud_detection_pipeline.pkl")
    with open("model_metrics.json", "w") as f:
        json.dump({"logistic_regression": lr_metrics, "xgboost": xgb_metrics}, f, indent=2)

    save_model_charts(lr_metrics, xgb_metrics, y_test, lr_probs, xgb_probs, xgb_pipeline)
    print("\nSaved upgraded fraud_detection_pipeline.pkl and model_metrics.json!")


if __name__ == "__main__":
    main()