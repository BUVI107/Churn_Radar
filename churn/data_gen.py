"""Synthetic stand-in for the FinTech churn dataset.

The real file (100,000 rows, 17 columns) is shared on Google Drive. Put it at
`data/raw/churn_data.csv` and the pipeline will use it. Until then this generator
produces data with the *same schema* and realistic problems (missing values,
duplicates, invalid values, messy categories, outliers) so every stage can run.

    python -m churn.data_gen
"""
import numpy as np
import pandas as pd

from .config import RAW_PATH, RANDOM_STATE


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def generate(n: int = 100_000, seed: int = RANDOM_STATE, target_rate: float = 0.20) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    eng = rng.normal(0, 1, n)  # latent engagement level drives most behaviour

    region = rng.choice(["Metro", "Tier 1", "Tier 2", "Tier 3"], n, p=[.35, .25, .25, .15])
    emp = rng.choice(["Salaried", "Self-Employed", "Business", "Student", "Freelancer"], n,
                     p=[.50, .20, .10, .10, .10])
    plan = rng.choice(["Basic", "Plus", "Premium"], n, p=[.55, .33, .12])
    risk_seg = rng.choice(["Low", "Medium", "High"], n, p=[.50, .35, .15])

    age = np.clip(rng.normal(36, 11, n), 18, 70).round().astype(int)
    base_inc = {"Salaried": 650_000, "Self-Employed": 800_000, "Business": 1_200_000,
                "Student": 150_000, "Freelancer": 500_000}
    income = np.array([base_inc[e] for e in emp]) * rng.lognormal(0, 0.45, n)
    income *= np.where(region == "Metro", 1.25, np.where(region == "Tier 3", 0.8, 1.0))
    income = income.round(-2)
    tenure = np.clip(rng.gamma(2.2, 14, n), 1, 120).round().astype(int)

    txns = rng.poisson(np.exp(2.15 + 0.45 * eng + 0.15 * (plan != "Basic")))
    spend = txns * rng.lognormal(np.log(1500), 0.5, n) * np.clip(income / 650_000, 0.3, 3) ** 0.5
    spend = np.minimum(spend, income / 12 * 0.9).round(0)
    balance = (income / 12) * rng.lognormal(np.log(1.4) + 0.3 * eng, 0.7, n)
    balance = balance.round(0)
    failed = rng.poisson(0.45 + 0.35 * (risk_seg == "High") + 0.2 * (plan == "Basic"))
    tickets = rng.poisson(0.6 + 0.2 * (failed > 1))
    days_login = np.minimum(rng.exponential(9 * np.exp(-0.55 * eng)), 365).round().astype(int)
    goal = rng.binomial(1, np.clip(0.42 + 0.10 * eng, 0.05, 0.95))
    auto = rng.binomial(1, np.clip(0.33 + 0.08 * eng + 0.1 * (plan != "Basic"), 0.05, 0.95))

    z = lambda v: (v - v.mean()) / v.std()
    logit = (0.95 * z(np.log1p(days_login)) - 0.75 * z(txns) - 0.35 * z(tenure)
             + 0.35 * z(failed) + 0.30 * z(tickets) - 0.55 * goal - 0.65 * auto
             - 0.30 * z(np.log1p(balance)) + 0.30 * (plan == "Basic")
             + 0.20 * (risk_seg == "High") + rng.normal(0, 0.6, n))
    intercept = _calibrate(logit, target_rate)  # hit the target churn rate
    churn = rng.binomial(1, _sigmoid(logit + intercept))

    df = pd.DataFrame({
        "customer_id": np.arange(100001, 100001 + n),
        "age": age, "region": region, "employment_type": emp,
        "annual_income_inr": income, "account_tenure_months": tenure, "app_plan": plan,
        "risk_segment": risk_seg, "monthly_transactions": txns, "monthly_spend_inr": spend,
        "average_balance_inr": balance, "failed_payments_6m": failed,
        "support_tickets_6m": tickets, "days_since_last_login": days_login,
        "has_savings_goal": goal, "auto_save_enabled": auto, "churn_90d": churn,
    })
    return _inject_noise(df, rng)


def _calibrate(logit, target):
    lo, hi = -15.0, 15.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if _sigmoid(logit + mid).mean() > target:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def _inject_noise(df: pd.DataFrame, rng) -> pd.DataFrame:
    """Add the real-world problems the cleaning stage must handle."""
    df = df.copy()
    n = len(df)
    for col, rate in [("age", .02), ("annual_income_inr", .03), ("employment_type", .02),
                      ("average_balance_inr", .02), ("region", .01), ("monthly_spend_inr", .015)]:
        df.loc[rng.random(n) < rate, col] = np.nan
    idx = rng.choice(n, 120, replace=False)
    df.loc[idx[:60], "age"] = rng.choice([-5, 0, 150, 999], 60)           # invalid ages
    df.loc[idx[60:], "monthly_spend_inr"] = -rng.integers(100, 5000, 60)   # negative spend
    df.loc[rng.choice(n, 40, replace=False), "days_since_last_login"] = -1
    ridx = rng.choice(n, 400, replace=False)                               # messy categories
    df.loc[ridx[:200], "region"] = df.loc[ridx[:200], "region"].astype("string").str.upper()
    df.loc[ridx[200:], "app_plan"] = " " + df.loc[ridx[200:], "app_plan"].astype("string").str.lower() + " "
    oi = rng.choice(n, 150, replace=False)                                 # extreme outliers
    df.loc[oi[:75], "annual_income_inr"] = df.loc[oi[:75], "annual_income_inr"] * 25
    df.loc[oi[75:], "average_balance_inr"] = df.loc[oi[75:], "average_balance_inr"] * 40
    dups = df.sample(500, random_state=1)                                  # duplicate rows
    return pd.concat([df, dups], ignore_index=True).sample(frac=1, random_state=7).reset_index(drop=True)


if __name__ == "__main__":
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = generate()
    data.to_csv(RAW_PATH, index=False)
    print(f"Wrote {len(data):,} rows to {RAW_PATH}")
