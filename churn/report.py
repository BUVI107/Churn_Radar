"""Generate docs/PROJECT_REPORT.md from the saved artifacts, so the numbers always match the run.

    python -m churn.report
"""
import json

import pandas as pd

from . import config as C


def build() -> str:
    meta = json.loads(C.META_PATH.read_text())
    clean = json.loads(C.CLEAN_REPORT_PATH.read_text())
    eda = json.loads(C.EDA_INSIGHTS_PATH.read_text())
    comp = pd.DataFrame(meta["model_comparison"]).set_index("model")
    t = meta["test_metrics_optimised_threshold"]
    d = meta["test_metrics_default_threshold"]
    biz = meta["business_assumptions"]
    cuts = meta["risk_cutoffs"]
    best = meta["best_model"]
    imp = pd.DataFrame(meta["feature_importance"]).head(8)
    corr = list(eda["target_correlations"].items())[:5]
    rb = eda["churn_rate_by_bucket"]["days_since_last_login"]
    outl = pd.DataFrame(clean["outliers"]).T

    def md(df, fmt="{:.3f}"):
        df = df.copy()
        head = "| " + " | ".join([df.index.name or ""] + list(df.columns)) + " |"
        sep = "|" + "---|" * (len(df.columns) + 1)
        rows = ["| " + " | ".join([str(i)] + [fmt.format(v) if isinstance(v, float) else str(v) for v in r]) + " |"
                for i, r in df.iterrows()]
        return "\n".join([head, sep] + rows)

    cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    return f"""# FinTech Savings Account Dormancy & Customer Churn Prediction - Project Report

## 1. Problem statement
Digital banks lose revenue when savings customers quietly stop using the platform. The goal is to predict,
from demographics, account, transaction and engagement data, which customers will churn within the next
**90 days** (`churn_90d`), so that retention teams can act *before* the customer is gone.

## 2. Data
{clean['raw_rows']:,} raw rows x {clean['raw_columns']} columns; target `churn_90d` (1 = churned).
After cleaning: **{clean['clean_rows']:,} customers**, churn rate **{clean['churn_rate_pct']}%**
(imbalance {meta['imbalance_ratio']:.1f}:1).

## 3. Data cleaning & preprocessing
- **Duplicates:** {clean['exact_duplicate_rows']:,} exact duplicate rows removed; `customer_id` enforced as unique.
- **Inconsistent text:** whitespace, casing and placeholder tokens normalised (e.g. `' basic '`, `TIER 2`).
- **Invalid values** set to null then imputed: {sum(clean['invalid_values_set_to_null'].values()):,} cells
  (negative spend, impossible ages, negative login gaps, non-binary flags).
- **Missing values:** {sum(clean['missing_before_imputation'].values()):,} cells imputed with {clean['imputation_method']}.
  The sklearn pipeline repeats imputation so the deployed app tolerates missing inputs too.
- **Outliers (IQR):** detected with the 1.5xIQR rule, extreme values beyond 3xIQR winsorised so genuine
  high-value customers keep their signal.

{md(outl[['flagged_1.5xIQR', 'pct_flagged', 'capped']].rename_axis('feature'), '{}')}

## 4. Exploratory data analysis
Figures are in `reports/figures/`. Key findings:
- Overall churn rate {eda['churn_rate_pct']}%.
- Churn rises with login gap: {', '.join(f'{k} days: {v}%' for k, v in rb.items())}.
- Strongest correlations with churn: {', '.join(f'`{k}` ({v:+.2f})' for k, v in corr)}.
- Customers with a savings goal / auto-save enabled churn markedly less (see `02_churn_by_category.png`).

## 5. Feature engineering & preparation
- Engineered: `spend_to_income`, `balance_to_income`, `avg_txn_value`, `inactive_30d`.
- One-Hot Encoding for categoricals; StandardScaler for numerics (logistic regression only - trees do not need it).
- Imbalance handled with `class_weight`, probability calibration, PR-AUC and threshold optimisation.
- **Stratified 80:20 split**, then 20% of the training part held out as validation:
  train {meta['split_sizes']['train']:,} / validation {meta['split_sizes']['validation']:,} / test {meta['split_sizes']['test']:,}.

## 6. Models & evaluation (test set, threshold 0.5)
{md(comp[cols].rename_axis('model'))}

**Selected model: {best}** (highest validation PR-AUC - chosen on validation, never on test).
Probabilities are sigmoid-calibrated so the numbers can be read as real churn probabilities.

## 7. Threshold optimisation
Assumptions: value of retaining a customer {biz['customer_value_inr']:,.0f} INR, campaign cost
{biz['campaign_cost_inr']:,.0f} INR per contact, {biz['retention_success_rate']:.0%} save-rate.
Expected net benefit is swept over thresholds on the **validation** set; best threshold =
**{meta['thresholds']['cost_optimal']:.2f}** (F1-best {meta['thresholds']['f1_optimal']:.2f}).

| Test set | Threshold | Precision | Recall | F1 | Net benefit (INR) |
|---|---|---|---|---|---|
| Default | 0.50 | {d['precision']:.3f} | {d['recall']:.3f} | {d['f1']:.3f} | {d['net_benefit_inr']:,.0f} |
| Optimised | {t['threshold']:.2f} | {t['precision']:.3f} | {t['recall']:.3f} | {t['f1']:.3f} | {t['net_benefit_inr']:,.0f} |

Confusion matrix (optimised): TN {t['tn']:,} | FP {t['fp']:,} | FN {t['fn']:,} | TP {t['tp']:,}.

## 8. Customer risk prediction
Risk tiers on calibrated probabilities: **High** >= {cuts['high']:.0%}, **Medium** >= {cuts['medium']:.0%}
(the campaign threshold), **Low** below. Mix: {', '.join(f'{k} {v:,}' for k, v in meta['risk_mix'].items())}.
Customer-level output: `reports/churn_risk_report.csv`.

## 9. Business insights & recommendations
Top drivers (permutation importance): {', '.join(f'`{r.feature}`' for r in imp.itertuples())}.

| Risk level | Action |
|---|---|
| High | Personal outreach within 7 days: call or priority offer from the retention team |
| Medium | Automated journey: in-app nudges, e-mail series, targeted incentive |
| Low | Standard comms; cross-sell and loyalty rewards |

Per-driver playbook: re-engage inactive users with personalised nudges, promote auto-save and savings goals,
remove payment friction (failed payments), service-recovery calls for customers with many support tickets.

## 10. Conclusion
{best} gives the best balance of discrimination (ROC-AUC {comp.loc[best, 'roc_auc']:.3f},
PR-AUC {comp.loc[best, 'pr_auc']:.3f}), calibration and interpretability. At the business-optimised threshold
it identifies {t['recall']:.0%} of churners at {t['precision']:.0%} precision, giving the retention team a
ranked, actionable list well before dormancy occurs. Deployed as the Streamlit app in `app/`.
"""


def run():
    out = C.ROOT / "docs" / "PROJECT_REPORT.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(build())
    print(f"Wrote {out}")


if __name__ == "__main__":
    run()
