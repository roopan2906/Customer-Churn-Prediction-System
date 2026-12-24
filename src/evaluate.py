"""Evaluation script for the held-out test set.

Loads ``models/best_model.pkl``, evaluates it on ``data/processed/test.csv``,
saves annotated evaluation plots to ``reports/screenshots/``, and generates
``reports/metrics_comparison.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")
sns.set_theme(style="whitegrid")

TEST_PATH = Path("data/processed/test.csv")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
SCREENSHOTS_DIR = REPORTS_DIR / "screenshots"
TARGET_COL = "Churn"


def evaluate_model(
    test_path: Path = TEST_PATH,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> None:
    """Run full held-out evaluation and write plots + markdown report."""
    screenshots_dir = reports_dir / "screenshots"
    screenshots_dir.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(test_path)
    X_test = test_df.drop(columns=[TARGET_COL])
    y_test = test_df[TARGET_COL].values

    pipeline = joblib.load(models_dir / "best_model.pkl")
    bundle = joblib.load(models_dir / "preprocessing.pkl")
    best_model_name = bundle.get("best_model_name", "Best Model")
    summary_df = pd.read_csv(models_dir / "metrics_summary.csv")

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    test_auc = roc_auc_score(y_test, y_prob)
    test_f1 = f1_score(y_test, y_pred)
    test_prec = precision_score(y_test, y_pred)
    test_rec = recall_score(y_test, y_pred)
    test_acc = float(np.mean(y_pred == y_test))
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print(f"=== Held-Out Test Set Evaluation ({best_model_name}) ===")
    print(classification_report(y_test, y_pred, target_names=["Retained (0)", "Churned (1)"]))
    print(f"Test ROC-AUC: {test_auc:.4f} | F1: {test_f1:.4f} | Recall: {test_rec:.4f} | Precision: {test_prec:.4f}")

    # 1. Confusion Matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted Retain", "Predicted Churn"],
        yticklabels=["Actual Retain", "Actual Churn"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {best_model_name} (Test Set)")
    plt.tight_layout()
    fig.savefig(screenshots_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#1f77b4", lw=2.2, label=f"{best_model_name} (AUC = {test_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random Classifier (0.5000)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve (Test Set)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(screenshots_dir / "roc_curve.png", dpi=150)
    plt.close(fig)

    # 3. Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = auc(recall, precision)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, color="#ff7f0e", lw=2.2, label=f"PR-AUC = {pr_auc:.4f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve (Test Set)")
    ax.legend(loc="lower left")
    plt.tight_layout()
    fig.savefig(screenshots_dir / "precision_recall_curve.png", dpi=150)
    plt.close(fig)

    # 4. Predicted Probability Distribution (Calibration Check)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.histplot(y_prob[y_test == 0], bins=25, color="#4C72B0", alpha=0.55, label="Actual Retain (0)", stat="density", ax=ax)
    sns.histplot(y_prob[y_test == 1], bins=25, color="#DD8452", alpha=0.55, label="Actual Churn (1)", stat="density", ax=ax)
    ax.axvline(0.5, color="black", linestyle="--", lw=1.2, label="Threshold (0.5)")
    ax.set_xlabel("Predicted Churn Probability")
    ax.set_title("Predicted Probability Distribution (Test Set)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(screenshots_dir / "probability_distribution.png", dpi=150)
    plt.close(fig)

    # Markdown report
    table_rows = []
    for _, r in summary_df.iterrows():
        table_rows.append(
            f"| {r['model']} | "
            f"{r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f} | "
            f"{r['precision_mean']:.4f} ± {r['precision_std']:.4f} | "
            f"{r['recall_mean']:.4f} ± {r['recall_std']:.4f} | "
            f"{r['f1_mean']:.4f} ± {r['f1_std']:.4f} | "
            f"{r['roc_auc_mean']:.4f} ± {r['roc_auc_std']:.4f} |"
        )
    table_md = "\n".join(table_rows)

    report_md = f"""# Model Metrics Comparison & Error Analysis

## 5-Fold Stratified Cross-Validation Results (Training Set)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
{table_md}

## Winning Model

**{best_model_name}** achieved the highest cross-validated **ROC-AUC ({summary_df.loc[0, 'roc_auc_mean']:.4f} ± {summary_df.loc[0, 'roc_auc_std']:.4f})** with strong **Recall ({summary_df.loc[0, 'recall_mean']:.4f})**.

### Held-Out Test Set Performance ({best_model_name})

| Metric | Value |
| :--- | :---: |
| Accuracy | {test_acc:.4f} |
| Precision (Churn=1) | {test_prec:.4f} |
| Recall (Churn=1) | {test_rec:.4f} |
| F1-Score (Churn=1) | {test_f1:.4f} |
| ROC-AUC | {test_auc:.4f} |
| PR-AUC | {pr_auc:.4f} |

### Confusion Matrix Breakdown (Test Set, n={len(y_test)})

- **True Negatives (TN):** {tn} — correctly identified retained customers
- **False Positives (FP):** {fp} — retained customers flagged as churn risk
- **False Negatives (FN):** {fn} — churners missed by the model
- **True Positives (TP):** {tp} — churners correctly flagged for retention

## Which Metric Matters Most for Churn?

For customer churn, **Recall and F1-score for the minority class (Churn=1)** alongside **ROC-AUC** matter most:
- Missing an actual churner (**False Negative**) costs 5–7× more than retaining them, because you lose future recurring revenue and must pay acquisition costs to replace them.
- **False Positives** trigger a low-cost retention offer (discount or check-in call), which is far cheaper than losing a subscriber.
- **ROC-AUC** provides a threshold-independent ranking metric to compare models cleanly under class imbalance.

## Error Analysis

- The SMOTE-trained model deliberately favors higher recall ({test_rec:.2%}) at the cost of some false positives ({fp}), which is appropriate when retention outreach is inexpensive relative to customer lifetime value.
- Remaining false negatives ({fn}) are typically borderline customers with moderate tenure or mixed protective signals whose predicted probabilities sit near the 0.50 decision boundary.

## Plots

- `reports/screenshots/confusion_matrix.png`
- `reports/screenshots/roc_curve.png`
- `reports/screenshots/precision_recall_curve.png`
- `reports/screenshots/probability_distribution.png`
"""
    (reports_dir / "metrics_comparison.md").write_text(report_md, encoding="utf-8")
    print(f"Saved plots to {screenshots_dir} and report to {reports_dir / 'metrics_comparison.md'}")


def main() -> None:
    """CLI entrypoint for model evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate best churn prediction model.")
    parser.add_argument("--test-path", type=Path, default=TEST_PATH)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args()
    evaluate_model(args.test_path, args.models_dir, args.reports_dir)


if __name__ == "__main__":
    main()
