# Project Requirement & Deliverable Checklist

This checklist maps the submitted GUVI/HCL project brief (`FINTECH(1).docx`) to the files in this repository. Status describes what is present in this ZIP, not independent validation of real-world model performance.

| Brief requirement | Repository evidence | Status / note |
|---|---|---|
| Data collection; 100,000 customer rows; target `churn_90d` | `data/raw/churn_data.csv`; `churn/config.py` | Present as **synthetic demo data**; replace with the official dataset for final evaluation |
| Data cleaning: missing values, duplicates, invalid values, types, outliers | `churn/cleaning.py`; `reports/cleaning_report.json` | Present |
| EDA: churn rate, demographics, account/transaction behaviour, charts and correlations | `churn/eda.py`; `reports/eda_insights.json`; `reports/figures/` | Present |
| Feature engineering | `churn/features.py` | Present |
| One-hot encoding and numerical scaling | `churn/modeling.py` | Present in preprocessing pipelines |
| Stratified 80:20 train/test split | `churn/modeling.py`; `models/metadata.json` | Present; train portion further split for validation |
| Logistic Regression, Random Forest, Extra Trees | `churn/modeling.py` | Present |
| Accuracy, precision, recall, F1, ROC-AUC, PR-AUC | `churn/modeling.py`; `reports/model_comparison.csv`; metadata | Present |
| Threshold optimisation using validation data | `churn/modeling.py`; `reports/threshold_analysis.csv` | Present |
| Customer risk categories and customer-level report | `churn/inference.py`; `reports/churn_risk_report.csv` | Present |
| Business insights and retention recommendations | `app/streamlit_app.py`; `docs/PROJECT_REPORT.md` | Present |
| Streamlit interactive dashboard and individual prediction | `app/streamlit_app.py` | Present |
| Bulk customer CSV scoring and downloadable output | `app/streamlit_app.py` | Present |
| MySQL schema and cleaned-data loader | `sql/schema.sql`; `churn/db.py` | Present; MySQL Server and credentials must be configured separately |
| Source code | `app/`, `churn/`, `run_pipeline.py` | Present |
| Detailed project documentation | `docs/PROJECT_REPORT.md`; `README.md` | Present |
| Automated tests | `tests/test_pipeline.py` | Present; run locally before submission |
| Professional app logo | `assets/churn_radar_app_icon.png`; Streamlit sidebar/page icon | Added and integrated |

## Important gaps before final academic submission

1. **Use the official dataset from the brief.** The brief specifies 100,000 customer records and the target `churn_90d`; the current bundled dataset is synthetic. The brief's linked dataset is the authoritative source.
2. **Re-run the complete pipeline on the official dataset.** Regenerate cleaning reports, EDA, model comparisons, thresholds, model artifacts and risk report. Do not retain synthetic-data metrics as if they were official-data results.
3. **Verify MySQL on the machine used for evaluation.** The code and schema are included, but a running MySQL service and valid credentials are environment prerequisites.
4. **Run the tests and manually verify all six Streamlit pages.** Automated tests do not replace a live UI walkthrough.
5. **Production features are outside the submitted brief and are not included:** authentication, role-based access, audit logging, deployment hosting, monitoring and production security. Do not claim these are implemented.
6. **SHAP is not part of the submitted brief and is not included.** The app currently uses model-relative feature explanation/permutation importance, not SHAP explanations.
