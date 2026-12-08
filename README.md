<<<<<<< HEAD
# Churn Radar
### FinTech Savings Account Dormancy & Customer Churn Prediction Using Machine Learning

Churn Radar is a Streamlit-based decision-support prototype that estimates whether a savings-account customer is likely to churn within the next 90 days (`churn_90d`). It includes data cleaning, exploratory analysis, feature engineering, model comparison, threshold optimisation, customer-level risk scoring, CSV exports and an optional MySQL loading script.

> **Dataset transparency:** The dataset currently bundled with this ZIP is synthetic/demo data. It is not a real bank/customer dataset. The included metrics are results from this bundled synthetic dataset and must not be represented as validated performance on real banking customers.

## Features
- Data validation, duplicate removal, missing-value imputation and IQR outlier treatment.
- EDA charts and summary insights.
- Engineered behavioural features and preprocessing pipelines.
- Logistic Regression, Random Forest and Extra Trees model comparison.
- Accuracy, precision, recall, F1, ROC-AUC and PR-AUC evaluation.
- Validation-based threshold optimisation using configurable business assumptions.
- Low / Medium / High customer risk categorisation.
- Streamlit dashboard, individual prediction form, bulk CSV scoring and downloadable risk reports.
- MySQL schema and optional data loader.
- Automated tests.

## Project structure
```text
fintech-churn/
├── app/                  # Streamlit application
├── assets/               # Churn Radar app icon
├── churn/                # Cleaning, EDA, features, modelling, inference, DB
├── data/
│   ├── raw/              # Input dataset (synthetic demo data)
│   └── processed/        # Cleaned dataset
├── docs/                 # Project report and requirement checklist
├── models/               # Trained model and metadata
├── reports/              # Metrics, risk register, EDA outputs and figures
├── sql/                  # MySQL schema and analysis queries
├── tests/                # Automated tests
├── run_pipeline.py       # Rebuild data/model/report artifacts
├── run_local.bat         # Windows one-click local launcher
└── requirements.txt
```

## Run locally (Windows)

Open a terminal in the project root (the folder containing `requirements.txt`).

### Option A — Git Bash
```bash
python -m venv venv
source venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

### Option B — PowerShell
```powershell
py -3 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```
If PowerShell blocks activation, use Git Bash commands above or run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` for the current terminal only.

Then open **http://localhost:8501**.

### Quick launch
Double-click `run_local.bat`. It creates the virtual environment if needed, installs requirements and starts Streamlit.

### Important environment note
Always activate `venv` before installing packages. Use `python -m pip` and `python -m streamlit` so packages and the app run with the same interpreter. If you see `streamlit: command not found`, activate the environment and use `python -m streamlit run app/streamlit_app.py`.

## Rebuild the full pipeline
The existing cleaned data, trained model and reports are already included, so you can launch the dashboard without retraining.

To regenerate the artifacts:
```bash
python run_pipeline.py --skip-mysql
```
This runs cleaning, EDA, model training/evaluation and report generation. The optional MySQL step is skipped.

## Optional MySQL setup
1. Install and start MySQL Server.
2. Copy `.env.example` to `.env` and update the connection values.
3. Set those environment variables in your terminal/session (the app itself uses the bundled CSV/model artifacts and does not require MySQL just to launch).
4. Run:
```bash
python -m churn.db
```
Never commit `.env` or real database credentials. The `.gitignore` excludes `.env` and Streamlit secrets.

## Run tests
```bash
python -m pytest -q
```

## Model artifacts and interpretation
- `models/churn_model.joblib`: fitted inference model.
- `models/metadata.json`: split sizes, evaluation metrics, thresholds, feature importance and model metadata.
- `reports/model_comparison.csv`: model comparison.
- `reports/threshold_analysis.csv`: threshold sweep.
- `reports/churn_risk_report.csv`: customer-level scored report.
- `docs/PROJECT_REPORT.md`: methodology and reported results.

The current metadata selects Logistic Regression based on validation PR-AUC. The report records test metrics at both default and business-optimised thresholds. Business value calculations use illustrative assumptions (customer value ₹3,000, contact cost ₹200, save rate 30%); replace these with defensible business inputs before making operational decisions.

## Limitations
- Synthetic data cannot establish real-world banking performance or fairness.
- Threshold economics are illustrative and depend on business assumptions.
- This is a project/demo application, not a production banking system. It does not include production authentication, authorisation, audit controls, monitoring, or regulatory review.
- Do not upload real customer financial or personally identifiable data to an unsecured demo deployment.
=======
# Churn_Radar
An ML-powered FinTech customer churn prediction system that identifies savings account customers at risk of becoming inactive within 90 days. Features data analytics, predictive modeling, customer risk segmentation, interactive Streamlit dashboards, and actionable retention insights.
>>>>>>> c5cb77a4e0ed54035be9034f8c35504aef26dfe1
