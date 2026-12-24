# Customer Churn Prediction System

Production-style end-to-end machine learning system that predicts telco customer churn — covering data preparation, exploratory data analysis, leakage-free preprocessing & SMOTE, 5-model cross-validated experimentation, SHAP interpretability, FastAPI deployment, and Docker packaging.

## Problem Statement

Customer acquisition costs **5–7× more** than retaining an existing customer. Identifying high-risk subscribers before they cancel lets retention teams deploy targeted incentives (contract upgrades, auto-pay credits, support bundles) that protect recurring revenue.

## Architecture

```mermaid
flowchart LR
    A[Raw Data] --> B[EDA Notebook]
    A --> C[Data Preparation]
    C --> D[StandardScaler + OHE + SMOTE]
    D --> E[5 Models + 5-Fold Stratified CV]
    E --> F[Best Model Selection]
    F --> G[Test Evaluation & Plots]
    F --> H[SHAP Interpretability]
    F --> I[FastAPI Service]
    I --> J[Docker + Optional MongoDB]
```

## Tech Stack

- **Data & ML:** Python 3.11, pandas, NumPy, scikit-learn, imbalanced-learn (SMOTE), XGBoost, LightGBM
- **Interpretability & Visualization:** SHAP, matplotlib, seaborn, Jupyter
- **Serving & Packaging:** FastAPI, Pydantic v2, Uvicorn, Docker, docker-compose (optional MongoDB logging profile)

## Dataset

- Schema: **Telco Customer Churn** (IBM / Blastchar Kaggle dataset): **7,043 customers × 21 features** (demographics, services, contract, billing, churn label).
- *Note:* Because outbound access to Kaggle is restricted in this sandbox, `src/data_preparation.py` generates a realistic synthetic dataset matching the exact 7,043 × 21 schema (including 11 blank `TotalCharges` entries for `tenure == 0` and realistic churn log-odds relationships).
- Class balance: **5,267 retained (74.78%)** vs **1,776 churned (25.22%)**.
- Stratified split: **5,634 train / 1,409 test** (`random_state=42`).

## Model Results (Actual Runs)

*Goal stated in spec: ROC-AUC ≈ 0.88–0.92, F1 ≈ 0.80–0.86.* Below are the **actual** 5-fold stratified CV results on the training set (with SMOTE inside the pipeline):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Best)** | 0.8035 ± 0.0085 | 0.5656 ± 0.0149 | 0.8262 ± 0.0191 | 0.6715 ± 0.0151 | **0.8808 ± 0.0081** |
| LightGBM | 0.8211 ± 0.0110 | 0.6301 ± 0.0226 | 0.7059 ± 0.0285 | 0.6656 ± 0.0216 | 0.8778 ± 0.0074 |
| XGBoost | 0.8095 ± 0.0118 | 0.5949 ± 0.0211 | 0.7755 ± 0.0268 | 0.6731 ± 0.0203 | 0.8771 ± 0.0095 |
| Random Forest | 0.7950 ± 0.0103 | 0.5670 ± 0.0176 | 0.7952 ± 0.0280 | 0.6617 ± 0.0186 | 0.8751 ± 0.0104 |
| Decision Tree | 0.7975 ± 0.0084 | 0.5736 ± 0.0138 | 0.7678 ± 0.0273 | 0.6565 ± 0.0126 | 0.8502 ± 0.0104 |

### Held-Out Test Set (Logistic Regression, n = 1,409)

- **ROC-AUC:** `0.8830`
- **Recall (Churn=1):** `0.8056`
- **F1-Score (Churn=1):** `0.6643`
- **Precision (Churn=1):** `0.5652`
- **Accuracy:** `0.79`

See `reports/metrics_comparison.md` for full error analysis and confusion matrix breakdown.

## SHAP Interpretability

Full rankings and 5 business retention strategies are in `reports/shap_analysis.md`.
Top drivers of churn risk include:
1. `tenure` — shorter tenure sharply increases churn probability.
2. `Contract` (`One year` / `Two year`) — multi-year contracts strongly reduce churn.
3. `InternetService_Fiber optic` — higher churn risk compared to DSL / no internet.
4. `PaymentMethod_Electronic check` — higher billing friction increases churn.
5. `TechSupport_Yes` / `OnlineSecurity_Yes` — protective add-ons reduce attrition.

**Sample business insight:** Early-tenure month-to-month fiber subscribers paying by electronic check are the highest-risk segment; offering a 12-month contract discount + auto-pay credit + 3-month free TechSupport trial targets all major risk drivers simultaneously.

## Screenshots

| Confusion Matrix | ROC Curve | SHAP Summary |
| :---: | :---: | :---: |
| ![Confusion Matrix](reports/screenshots/confusion_matrix.png) | ![ROC Curve](reports/screenshots/roc_curve.png) | ![SHAP Summary](reports/screenshots/shap_summary.png) |

## How to Run

### Local

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/data_preparation.py
PYTHONPATH=. python src/train.py
PYTHONPATH=. python src/evaluate.py
PYTHONPATH=. python src/explain.py

uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### Docker

```bash
docker compose up --build
# With optional MongoDB prediction logging:
docker compose --profile logging up --build
```

### Sample API Request & Response

```bash
curl -s http://localhost:8000/health | jq
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @api/sample_request.json | jq
```

Example response:
```json
{
  "churn_probability": 0.9624,
  "risk_band": "high",
  "top_risk_factors": [
    "tenure",
    "InternetService_Fiber optic",
    "PaymentMethod_Electronic check"
  ],
  "model_name": "Logistic Regression"
}
```

## Future Improvements

- **MLflow / W&B tracking** for experiment lineage and artifact registry
- **Decision threshold tuning** using expected business cost (FN vs FP matrix)
- **Automated retraining & drift monitoring** pipeline (Evidently + GitHub Actions)
- **SHAP-based real-time per-request explanations** cached in Redis
