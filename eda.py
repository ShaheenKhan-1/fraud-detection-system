import os
import kagglehub
import matplotlib
matplotlib.use("Agg")  # Saves charts silently without popping up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")
CHARTS_DIR = "charts"
os.makedirs(CHARTS_DIR, exist_ok=True)


def load_dataset() -> pd.DataFrame:
    """Load the cached Kaggle dataset with memory-efficient types."""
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


def save_chart(filename: str):
    path = os.path.join(CHARTS_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def main():
    df = load_dataset()
    df["balanceDiffOrig"] = df["oldbalanceOrg"] - df["newbalanceOrig"]
    df["balanceDiffDest"] = df["newbalanceDest"] - df["oldbalanceDest"]

    # Print quick summary stats for your report
    fraud_count = int(df["isFraud"].sum())
    total_rows = len(df)
    print(f"\nTotal Transactions: {total_rows:,}")
    print(f"Fraudulent Transactions: {fraud_count:,} ({fraud_count / total_rows * 100:.2f}%)\n")

    # 1. Transaction Type Distribution
    plt.figure(figsize=(8, 5))
    type_counts = df["type"].value_counts()
    ax = sns.barplot(x=type_counts.index, y=type_counts.values, color="skyblue")
    ax.set_title("Transaction Count by Type", fontsize=14, fontweight="bold")
    ax.set_xlabel("Transaction Type")
    ax.set_ylabel("Number of Transactions")
    save_chart("01_transaction_types.png")

    # 2. Fraud Rate by Transaction Type
    plt.figure(figsize=(8, 5))
    fraud_rate = (df.groupby("type")["isFraud"].mean() * 100).sort_values(ascending=False)
    ax = sns.barplot(x=fraud_rate.index, y=fraud_rate.values, color="salmon")
    ax.set_title("Fraud Rate (%) by Transaction Type", fontsize=14, fontweight="bold")
    ax.set_xlabel("Transaction Type")
    ax.set_ylabel("Fraud Rate (%)")
    save_chart("02_fraud_rate_by_type.png")

    # 3. Log-Scaled Transaction Amount Distribution
    plt.figure(figsize=(8, 5))
    log_amounts = np.log1p(df["amount"])
    sns.histplot(log_amounts, bins=60, color="seagreen")
    plt.title("Transaction Amount Distribution (Log Scale)", fontsize=14, fontweight="bold")
    plt.xlabel("log(Amount + 1)")
    plt.ylabel("Frequency")
    save_chart("03_amount_distribution.png")

    # 4. Transaction Amount vs. Fraud (Filtered Under 50k for Readability)
    # Sampling non-fraud rows keeps plotting fast without changing the distribution
    under_50k = df[df["amount"] < 50000]
    fraud_sample = under_50k[under_50k["isFraud"] == 1]
    legit_sample = under_50k[under_50k["isFraud"] == 0].sample(
        n=min(100_000, len(under_50k[under_50k["isFraud"] == 0])), random_state=42
    )
    plot_df = pd.concat([fraud_sample, legit_sample])

    plt.figure(figsize=(7, 5))
    sns.boxplot(data=plot_df, x="isFraud", y="amount", palette=["#4CAF50", "#F44336"])
    plt.xticks([0, 1], ["Legitimate (0)", "Fraud (1)"])
    plt.title("Transaction Amount vs. Fraud (Under 50,000)", fontsize=14, fontweight="bold")
    plt.xlabel("Transaction Status")
    plt.ylabel("Amount")
    save_chart("04_amount_vs_fraud_boxplot.png")

    # 5. Correlation Matrix Heatmap
    num_cols = [
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "balanceDiffOrig",
        "balanceDiffDest",
        "isFraud",
    ]
    corr = df[num_cols].corr()
    plt.figure(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True)
    plt.title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
    save_chart("05_correlation_heatmap.png")

    # 6. Model Comparison Chart (Logistic Regression vs. XGBoost from train_model.py)
    metrics = ["Accuracy", "Fraud Recall", "Fraud Precision", "Fraud F1-Score"]
    lr_scores = [94.77, 93.95, 2.27, 4.44]
    xgb_scores = [99.70, 98.74, 29.65, 45.60]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - width / 2, lr_scores, width, label="Logistic Regression (Baseline)", color="#90A4AE")
    bars2 = ax.bar(x + width / 2, xgb_scores, width, label="XGBoost (Upgraded)", color="#1E88E5")

    ax.set_title("Model Performance Comparison (Test Set)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 110)
    ax.legend()

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    save_chart("06_model_comparison.png")
    print("\nAll 6 charts generated successfully in the 'charts/' folder!")


if __name__ == "__main__":
    main()