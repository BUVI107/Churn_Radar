# FinTech Savings Account Dormancy & Customer Churn Prediction - Project Report

## 1. Problem statement
Digital banks lose revenue when savings customers quietly stop using the platform. The goal is to predict,
from demographics, account, transaction and engagement data, which customers will churn within the next
**90 days** (`churn_90d`), so that retention teams can act *before* the customer is gone.

## 2. Data
100,500 raw rows x 17 columns; target `churn_90d` (1 = churned).
After cleaning: **100,000 customers**, churn rate **20.17%**
(imbalance 4.0:1).

## 3. Data cleaning & preprocessing
- **Duplicates:** 500 exact duplicate rows removed; `customer_id` enforced as unique.
- **Inconsistent text:** whitespace, casing and placeholder tokens normalised (e.g. `' basic '`, `TIER 2`).
- **Invalid values** set to null then imputed: 160 cells
  (negative spend, impossible ages, negative login gaps, non-binary flags).
- **Missing values:** 11,820 cells imputed with median (numeric), mode (categorical / binary).
  The sklearn pipeline repeats imputation so the deployed app tolerates missing inputs too.
- **Outliers (IQR):** detected with the 1.5xIQR rule, extreme values beyond 3xIQR winsorised so genuine
  high-value customers keep their signal.

| feature | flagged_1.5xIQR | pct_flagged | capped |
|---|---|---|---|
| age | 479.0 | 0.48 | 0.0 |
| annual_income_inr | 4392.0 | 4.39 | 996.0 |
| account_tenure_months | 3172.0 | 3.17 | 342.0 |
| monthly_transactions | 3137.0 | 3.14 | 357.0 |
| monthly_spend_inr | 5318.0 | 5.32 | 1280.0 |
| average_balance_inr | 7603.0 | 7.6 | 3049.0 |
| failed_payments_6m | 2701.0 | 2.7 | 68.0 |
| support_tickets_6m | 2655.0 | 2.65 | 59.0 |
| days_since_last_login | 7343.0 | 7.34 | 2593.0 |

## 4. Exploratory data analysis
Figures are in `reports/figures/`. Key findings:
- Overall churn rate 20.17%.
- Churn rises with login gap: 0-3 days: 6.4%, 4-7 days: 14.07%, 8-14 days: 23.5%, 15-30 days: 37.65%, 31-60 days: 58.94%.
- Strongest correlations with churn: `days_since_last_login` (+0.38), `monthly_transactions` (-0.29), `monthly_spend_inr` (-0.20), `average_balance_inr` (-0.14), `auto_save_enabled` (-0.14).
- Customers with a savings goal / auto-save enabled churn markedly less (see `02_churn_by_category.png`).

## 5. Feature engineering & preparation
- Engineered: `spend_to_income`, `balance_to_income`, `avg_txn_value`, `inactive_30d`.
- One-Hot Encoding for categoricals; StandardScaler for numerics (logistic regression only - trees do not need it).
- Imbalance handled with `class_weight`, probability calibration, PR-AUC and threshold optimisation.
- **Stratified 80:20 split**, then 20% of the training part held out as validation:
  train 64,000 / validation 16,000 / test 20,000.

## 6. Models & evaluation (test set, threshold 0.5)
| model | accuracy | precision | recall | f1 | roc_auc | pr_auc |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.829 | 0.641 | 0.346 | 0.450 | 0.832 | 0.570 |
| Random Forest | 0.826 | 0.617 | 0.367 | 0.460 | 0.827 | 0.558 |
| Extra Trees | 0.826 | 0.623 | 0.345 | 0.444 | 0.825 | 0.548 |

**Selected model: Logistic Regression** (highest validation PR-AUC - chosen on validation, never on test).
Probabilities are sigmoid-calibrated so the numbers can be read as real churn probabilities.

## 7. Threshold optimisation
Assumptions: value of retaining a customer 3,000 INR, campaign cost
200 INR per contact, 30% save-rate.
Expected net benefit is swept over thresholds on the **validation** set; best threshold =
**0.21** (F1-best 0.28).

| Test set | Threshold | Precision | Recall | F1 | Net benefit (INR) |
|---|---|---|---|---|---|
| Default | 0.50 | 0.641 | 0.346 | 0.450 | 821,500 |
| Optimised | 0.21 | 0.441 | 0.736 | 0.551 | 1,325,400 |

Confusion matrix (optimised): TN 12,197 | FP 3,768 | FN 1,065 | TP 2,970.

## 8. Customer risk prediction
Risk tiers on calibrated probabilities: **High** >= 50%, **Medium** >= 21%
(the campaign threshold), **Low** below. Mix: Low 66,370, Medium 22,728, High 10,902.
Customer-level output: `reports/churn_risk_report.csv`.

## 9. Business insights & recommendations
Top drivers (permutation importance): `days_since_last_login`, `monthly_transactions`, `failed_payments_6m`, `auto_save_enabled`, `support_tickets_6m`, `inactive_30d`, `account_tenure_months`, `has_savings_goal`.

| Risk level | Action |
|---|---|
| High | Personal outreach within 7 days: call or priority offer from the retention team |
| Medium | Automated journey: in-app nudges, e-mail series, targeted incentive |
| Low | Standard comms; cross-sell and loyalty rewards |

Per-driver playbook: re-engage inactive users with personalised nudges, promote auto-save and savings goals,
remove payment friction (failed payments), service-recovery calls for customers with many support tickets.

## 10. Conclusion
Logistic Regression gives the best balance of discrimination (ROC-AUC 0.832,
PR-AUC 0.570), calibration and interpretability. At the business-optimised threshold
it identifies 74% of churners at 44% precision, giving the retention team a
ranked, actionable list well before dormancy occurs. Deployed as the Streamlit app in `app/`.
