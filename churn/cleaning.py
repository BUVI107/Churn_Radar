"""Stage 1 - data cleaning & preprocessing.

    python -m churn.cleaning

Steps: validate schema -> standardise text -> coerce types -> drop duplicates ->
flag invalid values -> impute -> IQR outlier detection & capping. Writes the cleaned
CSV plus a JSON audit trail (reports/cleaning_report.json).
"""
import json
import re

import numpy as np
import pandas as pd

from . import config as C

PLACEHOLDERS = {"", "nan", "none", "null", "n/a", "na", "?", "unknown", "-"}


def _normalise_text(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    s = s.mask(s.str.lower().isin(PLACEHOLDERS))
    s = s.str.title()
    return s.str.replace(r"(?i)^tier\s*[-_]?\s*(\d)$", r"Tier \1", regex=True)


def load_raw() -> pd.DataFrame:
    if not C.RAW_PATH.exists():
        print(f"[warn] {C.RAW_PATH} not found - generating a synthetic stand-in dataset.")
        from .data_gen import generate
        C.RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
        generate().to_csv(C.RAW_PATH, index=False)
    return pd.read_csv(C.RAW_PATH)


def iqr_bounds(s: pd.Series, k: float):
    q1, q3 = s.quantile(.25), s.quantile(.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr, iqr


def clean(df: pd.DataFrame):
    report = {"raw_rows": int(len(df)), "raw_columns": int(df.shape[1])}
    missing_cols = [c for c in [C.ID_COL, C.TARGET] + C.RAW_FEATURES if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}")
    df = df[[C.ID_COL] + C.RAW_FEATURES + [C.TARGET]].copy()

    # 1. standardise categoricals ------------------------------------------------
    for col in C.RAW_CATEGORICAL:
        df[col] = _normalise_text(df[col])

    # 2. enforce numeric dtypes ----------------------------------------------------
    for col in C.RAW_NUMERIC + C.RAW_BINARY + [C.TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 3. duplicates --------------------------------------------------------------
    report["exact_duplicate_rows"] = int(df.duplicated().sum())
    df = df.drop_duplicates()
    report["duplicate_customer_ids_after_exact"] = int(df[C.ID_COL].duplicated().sum())
    df = df.drop_duplicates(subset=C.ID_COL, keep="first")

    # 4. invalid / inconsistent values -> NaN (then imputed) ------------------------
    invalid = {}
    for col, (lo, hi) in C.VALID_RANGES.items():
        bad = pd.Series(False, index=df.index)
        if lo is not None:
            bad |= df[col] < lo
        if hi is not None:
            bad |= df[col] > hi
        invalid[col] = int(bad.sum())
        df.loc[bad, col] = np.nan
    for col in C.RAW_BINARY + [C.TARGET]:
        bad = df[col].notna() & ~df[col].isin([0, 1])
        invalid[col] = int(bad.sum())
        df.loc[bad, col] = np.nan
    report["invalid_values_set_to_null"] = invalid

    # rows without a usable label cannot be used for supervised learning
    report["rows_dropped_missing_target"] = int(df[C.TARGET].isna().sum())
    df = df.dropna(subset=[C.TARGET])

    # 5. missing values ----------------------------------------------------------
    report["missing_before_imputation"] = {c: int(v) for c, v in df.isna().sum().items() if v}
    fills = {}
    for col in C.RAW_NUMERIC:
        fills[col] = float(df[col].median())
        df[col] = df[col].fillna(fills[col])
    for col in C.RAW_BINARY:
        fills[col] = int(df[col].mode().iloc[0])
        df[col] = df[col].fillna(fills[col])
    for col in C.RAW_CATEGORICAL:
        fills[col] = str(df[col].mode().iloc[0])
        df[col] = df[col].fillna(fills[col])
    report["imputation_values"] = fills
    report["imputation_method"] = "median (numeric), mode (categorical / binary)"

    # 6. outliers: detect at 1.5xIQR, cap only extreme values at 3xIQR ---------------
    outliers = {}
    for col in C.RAW_NUMERIC:
        lo_m, hi_m, iqr = iqr_bounds(df[col], 1.5)
        flagged = int(((df[col] < lo_m) | (df[col] > hi_m)).sum())
        entry = {"flagged_1.5xIQR": flagged, "pct_flagged": round(100 * flagged / len(df), 2),
                 "capped": 0}
        if iqr > 0:
            lo_e, hi_e, _ = iqr_bounds(df[col], 3.0)
            lo_e = max(lo_e, C.VALID_RANGES[col][0] or lo_e)
            n_cap = int(((df[col] < lo_e) | (df[col] > hi_e)).sum())
            df[col] = df[col].clip(lo_e, hi_e)
            entry.update(capped=n_cap, cap_lower=float(lo_e), cap_upper=float(hi_e))
        outliers[col] = entry
    report["outliers"] = outliers
    report["outlier_policy"] = ("Outliers detected with the 1.5xIQR rule; only extreme values beyond "
                                "3xIQR are winsorised so legitimately high-value customers keep their signal.")

    for col in C.RAW_BINARY + [C.TARGET]:
        df[col] = df[col].astype(int)
    for col in ["age", "account_tenure_months", "monthly_transactions", "failed_payments_6m",
                "support_tickets_6m", "days_since_last_login"]:
        df[col] = df[col].round().astype(int)

    df = df.reset_index(drop=True)
    report["clean_rows"] = int(len(df))
    report["churn_rate_pct"] = round(100 * df[C.TARGET].mean(), 2)
    report["rows_removed_total"] = report["raw_rows"] - report["clean_rows"]
    return df, report


def run():
    raw = load_raw()
    df, report = clean(raw)
    C.CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    C.REPORT_DIR.mkdir(exist_ok=True)
    df.to_csv(C.CLEAN_PATH, index=False)
    C.CLEAN_REPORT_PATH.write_text(json.dumps(report, indent=2))
    print(f"Cleaned {report['raw_rows']:,} -> {report['clean_rows']:,} rows "
          f"(churn rate {report['churn_rate_pct']}%). Saved {C.CLEAN_PATH.name}")
    return df


if __name__ == "__main__":
    run()
