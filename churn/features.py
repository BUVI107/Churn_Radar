"""Feature engineering shared by training and the Streamlit app."""
import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with engineered behavioural ratios added.

    All ratios are NaN-safe so the sklearn imputer can deal with missing inputs.
    """
    out = df.copy()
    income = out["annual_income_inr"].where(out["annual_income_inr"] > 0)
    out["spend_to_income"] = (out["monthly_spend_inr"] * 12) / income
    out["balance_to_income"] = out["average_balance_inr"] / (income / 12)
    txns = out["monthly_transactions"].where(out["monthly_transactions"] > 0)
    out["avg_txn_value"] = out["monthly_spend_inr"] / txns
    out["inactive_30d"] = (out["days_since_last_login"] > 30).astype(float)
    out.loc[out["days_since_last_login"].isna(), "inactive_30d"] = np.nan
    return out.replace([np.inf, -np.inf], np.nan)
