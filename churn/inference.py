"""Scoring helpers used by the Streamlit app (and usable from notebooks / APIs)."""
import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .features import add_features
from .modeling import assign_risk

FEATURE_ORDER = C.NUMERIC + C.CATEGORICAL + C.BINARY

# Retention playbook: what to do when a feature is pushing a customer's risk up.
PLAYBOOK = {
    "days_since_last_login": "Re-engage: push notification / email with a personalised reason to log in.",
    "monthly_transactions": "Nudge usage: cashback or reward on the next few transactions.",
    "account_tenure_months": "Onboarding care: guided tour and a welcome-back offer for newer accounts.",
    "auto_save_enabled": "Promote auto-save: one-tap setup with a small bonus on the first deposit.",
    "has_savings_goal": "Prompt the customer to create a savings goal with a suggested target.",
    "failed_payments_6m": "Fix payment friction: proactive outreach and an easier retry flow.",
    "support_tickets_6m": "Service recovery: priority callback from a senior support agent.",
    "average_balance_inr": "Offer a higher-interest or bonus-rate tier to encourage balance growth.",
    "monthly_spend_inr": "Spend incentives: category-based cashback to rebuild habit.",
    "app_plan": "Offer a free trial of the Plus plan to show the extra value.",
}
RISK_ACTIONS = {
    "High": "Immediate outreach within 7 days: personal call or priority offer from the retention team.",
    "Medium": "Automated engagement journey: in-app nudges, email series and a targeted incentive.",
    "Low": "Maintain: standard communication; use for cross-sell and loyalty rewards.",
}


@lru_cache(maxsize=1)
def load_artifacts():
    model = joblib.load(C.MODEL_PATH)
    meta = json.loads(C.META_PATH.read_text())
    return model, meta


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in C.RAW_FEATURES if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return add_features(raw[C.RAW_FEATURES])[FEATURE_ORDER]


def predict_proba(raw: pd.DataFrame) -> np.ndarray:
    model, _ = load_artifacts()
    return model.predict_proba(prepare(raw))[:, 1]


def score(raw: pd.DataFrame, cuts: dict | None = None) -> pd.DataFrame:
    """Return the input with churn_probability and risk_category columns."""
    _, meta = load_artifacts()
    cuts = cuts or meta["risk_cutoffs"]
    p = predict_proba(raw)
    out = raw.copy()
    out["churn_probability"] = np.round(p, 4)
    out["risk_category"] = assign_risk(p, cuts)
    return out


def explain_customer(row: dict, top_n: int = 6) -> pd.DataFrame:
    """Model-agnostic what-if explanation.

    For each input, swap it with the typical (median / mode) customer's value and see how
    the churn probability moves. A positive impact means *this customer's value raises risk*.
    """
    _, meta = load_artifacts()
    ref = meta["reference_values"]
    base_df = pd.DataFrame([row])
    base = predict_proba(base_df)[0]
    records = []
    for col in C.RAW_FEATURES:
        if row[col] == ref[col]:
            continue
        alt = dict(row)
        alt[col] = ref[col]
        impact = base - predict_proba(pd.DataFrame([alt]))[0]
        records.append({"feature": col, "customer_value": row[col], "typical_value": ref[col],
                        "impact": float(impact)})
    df = pd.DataFrame(records)
    if df.empty:
        return df
    return df.reindex(df["impact"].abs().sort_values(ascending=False).index).head(top_n).reset_index(drop=True)
