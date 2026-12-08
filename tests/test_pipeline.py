import numpy as np
import pandas as pd

from churn import config as C
from churn.cleaning import clean
from churn.data_gen import generate
from churn.features import add_features
from churn.modeling import assign_risk, get_models, net_benefit


def test_cleaning_removes_problems():
    raw = generate(n=3000, seed=1)
    df, rep = clean(raw)
    assert df[C.ID_COL].is_unique
    assert df.isna().sum().sum() == 0
    assert df["age"].between(18, 100).all()
    assert (df["monthly_spend_inr"] >= 0).all()
    assert (df["days_since_last_login"] >= 0).all()
    assert set(df["app_plan"].unique()) <= {"Basic", "Plus", "Premium"}
    assert rep["exact_duplicate_rows"] > 0


def test_features_are_nan_safe():
    row = pd.DataFrame([{**{c: 1 for c in C.RAW_NUMERIC}, "monthly_transactions": 0,
                         **{c: "x" for c in C.RAW_CATEGORICAL}, **{c: 0 for c in C.RAW_BINARY}}])
    out = add_features(row)
    assert not np.isinf(out.select_dtypes("number")).any().any()


def test_models_fit_and_predict():
    df, _ = clean(generate(n=3000, seed=2))
    X = add_features(df[C.RAW_FEATURES])[C.NUMERIC + C.CATEGORICAL + C.BINARY]
    for name, pipe in get_models().items():
        p = pipe.fit(X, df[C.TARGET]).predict_proba(X)[:, 1]
        assert p.shape == (len(df),) and ((p >= 0) & (p <= 1)).all(), name


def test_risk_bands_and_benefit():
    cuts = {"high": 0.4, "medium": 0.2}
    assert list(assign_risk(np.array([0.1, 0.3, 0.9]), cuts)) == ["Low", "Medium", "High"]
    biz = {"customer_value_inr": 1000, "campaign_cost_inr": 100, "retention_success_rate": 0.5}
    assert net_benefit(10, 10, biz) == 10 * 500 - 20 * 100
