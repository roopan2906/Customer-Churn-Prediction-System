# SHAP Feature Importance & Business Insights

Model explained: **Logistic Regression** (`n=400` held-out test samples).

## Top 10 Features Ranked by Mean |SHAP|

| Rank | Feature | Mean \|SHAP\| | Direction of Effect | Interpretation |
| :---: | :--- | :---: | :--- | :--- |
| 1 | `Contract_Two year` | 0.9336 | Decreases churn ↓ | If `Contract_Two year` increases → churn probability goes **DOWN**. |
| 2 | `tenure` | 0.9028 | Decreases churn ↓ | If `tenure` increases → churn probability goes **DOWN**. |
| 3 | `Contract_One year` | 0.5884 | Decreases churn ↓ | If `Contract_One year` increases → churn probability goes **DOWN**. |
| 4 | `InternetService_Fiber optic` | 0.4614 | Increases churn ↑ | If `InternetService_Fiber optic` increases → churn probability goes **UP**. |
| 5 | `MonthlyCharges` | 0.4114 | Increases churn ↑ | If `MonthlyCharges` increases → churn probability goes **UP**. |
| 6 | `OnlineSecurity_Yes` | 0.2495 | Decreases churn ↓ | If `OnlineSecurity_Yes` increases → churn probability goes **DOWN**. |
| 7 | `Partner_Yes` | 0.2126 | Decreases churn ↓ | If `Partner_Yes` increases → churn probability goes **DOWN**. |
| 8 | `PaymentMethod_Electronic check` | 0.1833 | Increases churn ↑ | If `PaymentMethod_Electronic check` increases → churn probability goes **UP**. |
| 9 | `PaperlessBilling_Yes` | 0.1771 | Increases churn ↑ | If `PaperlessBilling_Yes` increases → churn probability goes **UP**. |
| 10 | `TechSupport_Yes` | 0.1622 | Decreases churn ↓ | If `TechSupport_Yes` increases → churn probability goes **DOWN**. |

## 5 Business Retention Strategies Mapped to SHAP Findings

1. **Convert Month-to-Month Customers to Annual Contracts** — Offer a 10–15% loyalty discount or waived setup fee for migrating to 1-year or 2-year plans.
2. **Targeted First-Year Onboarding (Low Tenure Protection)** — Trigger proactive check-in calls at days 30, 60, and 90 for new customers to resolve setup friction early.
3. **Price-Shield & Bundle Fiber Optic Subscribers** — Pair high-ARPU fiber plans with streaming or security perks so higher monthly bills deliver clear perceived value.
4. **Promote Auto-Pay Migration** — Incentivize Electronic check users to switch to automatic bank transfer or credit card billing with a one-time bill credit.
5. **Cross-Sell TechSupport & OnlineSecurity** — Bundle 3 months of free TechSupport/OnlineSecurity for at-risk internet customers to increase ecosystem stickiness.

## Plots

- `reports/screenshots/shap_summary.png`
- `reports/screenshots/shap_bar.png`
- `reports/screenshots/shap_force_churner.png`
- `reports/screenshots/shap_force_non_churner.png`
