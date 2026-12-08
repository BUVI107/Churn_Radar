"""Central configuration: paths, schema, business assumptions and the colour palette."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "churn_data.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "customers_clean.csv"
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
META_PATH = ROOT / "models" / "metadata.json"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
RISK_REPORT_PATH = REPORT_DIR / "churn_risk_report.csv"
CLEAN_REPORT_PATH = REPORT_DIR / "cleaning_report.json"
EDA_INSIGHTS_PATH = REPORT_DIR / "eda_insights.json"

# ---------------------------------------------------------------- schema
ID_COL = "customer_id"
TARGET = "churn_90d"
RAW_NUMERIC = [
    "age", "annual_income_inr", "account_tenure_months", "monthly_transactions",
    "monthly_spend_inr", "average_balance_inr", "failed_payments_6m",
    "support_tickets_6m", "days_since_last_login",
]
RAW_CATEGORICAL = ["region", "employment_type", "app_plan", "risk_segment"]
RAW_BINARY = ["has_savings_goal", "auto_save_enabled"]
RAW_FEATURES = RAW_NUMERIC + RAW_CATEGORICAL + RAW_BINARY

# engineered features (see churn/features.py)
ENG_NUMERIC = ["spend_to_income", "balance_to_income", "avg_txn_value"]
ENG_BINARY = ["inactive_30d"]

NUMERIC = RAW_NUMERIC + ENG_NUMERIC
CATEGORICAL = RAW_CATEGORICAL
BINARY = RAW_BINARY + ENG_BINARY

# domain validity rules used during cleaning: column -> (min, max)
VALID_RANGES = {
    "age": (18, 100),
    "annual_income_inr": (1, None),
    "account_tenure_months": (0, 600),
    "monthly_transactions": (0, None),
    "monthly_spend_inr": (0, None),
    "average_balance_inr": (0, None),
    "failed_payments_6m": (0, None),
    "support_tickets_6m": (0, None),
    "days_since_last_login": (0, 3650),
}

# ---------------------------------------------------------------- modelling
RANDOM_STATE = 42
TEST_SIZE = 0.20          # 80:20 split (stratified)
VAL_SIZE = 0.20           # share of the 80% training part kept for threshold selection

# Business assumptions for threshold optimisation (INR). Editable; the Streamlit
# app lets the user change them live.
BUSINESS = {
    "customer_value_inr": 3000.0,     # value of keeping one at-risk customer
    "campaign_cost_inr": 200.0,       # cost of contacting one customer
    "retention_success_rate": 0.30,   # share of contacted churners who are retained
}

RISK_LABELS = ["Low", "Medium", "High"]
HIGH_RISK_PROB = 0.50   # calibrated probability above which churn is more likely than not

# ---------------------------------------------------------------- palette
# Colour Hunt palette: https://colorhunt.co/palette/7d5a5af1d1d1f3e1e1faf2f2
PALETTE = {
    "primary": "#7D5A5A",   # deep mauve (headings, key marks)
    "rose": "#F1D1D1",      # soft rose (sidebar, accents)
    "blush": "#F3E1E1",     # card background
    "cream": "#FAF2F2",     # page background
    # derived tones so charts have enough contrast on the light backgrounds
    "ink": "#3B2A2A",       # body text
    "dark": "#5E3F3F",      # emphasis / "High" risk
    "mid": "#B98585",       # mid tone / "Medium" risk
    "light": "#DDB3B3",     # light tone / "Low" risk
    "teal": "#5A7D7D",      # complementary tone used for diverging scales
}
RISK_COLORS = {"High": PALETTE["dark"], "Medium": PALETTE["mid"], "Low": PALETTE["light"]}
