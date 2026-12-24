# Model Metrics Comparison & Error Analysis

## 5-Fold Stratified Cross-Validation Results (Training Set)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.7961 ± 0.0112 | 0.5658 ± 0.0160 | 0.8262 ± 0.0166 | 0.6715 ± 0.0151 | 0.8808 ± 0.0081 |
| LightGBM | 0.8211 ± 0.0123 | 0.6299 ± 0.0228 | 0.7059 ± 0.0236 | 0.6656 ± 0.0216 | 0.8778 ± 0.0074 |
| XGBoost | 0.8099 ± 0.0133 | 0.5947 ± 0.0214 | 0.7755 ± 0.0194 | 0.6731 ± 0.0203 | 0.8771 ± 0.0095 |
| Random Forest | 0.7948 ± 0.0129 | 0.5667 ± 0.0192 | 0.7952 ± 0.0194 | 0.6617 ± 0.0186 | 0.8751 ± 0.0104 |
| Decision Tree | 0.7975 ± 0.0089 | 0.5744 ± 0.0171 | 0.7678 ± 0.0327 | 0.6565 ± 0.0126 | 0.8502 ± 0.0104 |

## Winning Model

**Logistic Regression** achieved the highest cross-validated **ROC-AUC (0.8808 ± 0.0081)** with strong **Recall (0.8262)**.

### Held-Out Test Set Performance (Logistic Regression)

| Metric | Value |
| :--- | :---: |
| Accuracy | 0.7949 |
| Precision (Churn=1) | 0.5652 |
| Recall (Churn=1) | 0.8056 |
| F1-Score (Churn=1) | 0.6643 |
| ROC-AUC | 0.8830 |
| PR-AUC | 0.7096 |

### Confusion Matrix Breakdown (Test Set, n=1409)

- **True Negatives (TN):** 834 — correctly identified retained customers
- **False Positives (FP):** 220 — retained customers flagged as churn risk
- **False Negatives (FN):** 69 — churners missed by the model
- **True Positives (TP):** 286 — churners correctly flagged for retention

## Which Metric Matters Most for Churn?

For customer churn, **Recall and F1-score for the minority class (Churn=1)** alongside **ROC-AUC** matter most:
- Missing an actual churner (**False Negative**) costs 5–7× more than retaining them, because you lose future recurring revenue and must pay acquisition costs to replace them.
- **False Positives** trigger a low-cost retention offer (discount or check-in call), which is far cheaper than losing a subscriber.
- **ROC-AUC** provides a threshold-independent ranking metric to compare models cleanly under class imbalance.

## Error Analysis

- The SMOTE-trained model deliberately favors higher recall (80.56%) at the cost of some false positives (220), which is appropriate when retention outreach is inexpensive relative to customer lifetime value.
- Remaining false negatives (69) are typically borderline customers with moderate tenure or mixed protective signals whose predicted probabilities sit near the 0.50 decision boundary.

## Plots

- `reports/screenshots/confusion_matrix.png`
- `reports/screenshots/roc_curve.png`
- `reports/screenshots/precision_recall_curve.png`
- `reports/screenshots/probability_distribution.png`
