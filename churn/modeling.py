"""Stages 3-9 - feature prep, split, model comparison, threshold optimisation, risk report.

    python -m churn.modeling
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C
from .features import add_features


# ----------------------------------------------------------------- pipelines
def build_preprocessor(scale: bool) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), C.NUMERIC),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), C.CATEGORICAL),
        ("bin", SimpleImputer(strategy="most_frequent"), C.BINARY),
    ])


def _calibrated(clf):
    """class_weight fights imbalance but distorts probabilities; sigmoid calibration restores them
    so thresholds, risk tiers and expected-value maths use real churn probabilities."""
    return CalibratedClassifierCV(clf, method="sigmoid", cv=3)


def get_models() -> dict:
    rs = C.RANDOM_STATE
    return {
        "Logistic Regression": Pipeline([
            ("prep", build_preprocessor(scale=True)),
            ("clf", _calibrated(LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0, random_state=rs)))]),
        "Random Forest": Pipeline([
            ("prep", build_preprocessor(scale=False)),
            ("clf", _calibrated(RandomForestClassifier(n_estimators=150, max_depth=14, min_samples_leaf=20,
                                           class_weight="balanced_subsample", n_jobs=-1, random_state=rs)))]),
        "Extra Trees": Pipeline([
            ("prep", build_preprocessor(scale=False)),
            ("clf", _calibrated(ExtraTreesClassifier(n_estimators=150, max_depth=16, min_samples_leaf=20,
                                         class_weight="balanced_subsample", n_jobs=-1, random_state=rs)))]),
    }


# ------------------------------------------------------------------ metrics
def evaluate(y_true, proba, threshold=0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 3),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def net_benefit(tp, fp, biz) -> float:
    """Expected profit of a retention campaign that contacts everyone flagged (tp + fp)."""
    saved = tp * biz["retention_success_rate"] * biz["customer_value_inr"]
    return saved - (tp + fp) * biz["campaign_cost_inr"]


def threshold_sweep(y_true, proba, biz) -> pd.DataFrame:
    rows = []
    for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
        m = evaluate(y_true, proba, t)
        m["net_benefit_inr"] = net_benefit(m["tp"], m["fp"], biz)
        rows.append(m)
    return pd.DataFrame(rows)


def risk_cutoffs(campaign_threshold: float) -> dict:
    """Tiers on calibrated probabilities.

    Medium  >= campaign threshold (contacting pays off in expectation)
    High    >= HIGH_RISK_PROB    (churn more likely than not -> personal outreach)
    Low     otherwise
    """
    high = C.HIGH_RISK_PROB
    medium = min(float(campaign_threshold), high * 0.8)
    return {"high": round(high, 3), "medium": round(medium, 3), "campaign": round(float(campaign_threshold), 3)}


def assign_risk(proba, cuts) -> np.ndarray:
    return np.where(proba >= cuts["high"], "High", np.where(proba >= cuts["medium"], "Medium", "Low"))


def _curve_points(y, p, kind, n=120):
    if kind == "roc":
        a, b, _ = roc_curve(y, p)
    else:
        b, a, _ = precision_recall_curve(y, p)  # a=recall(x), b=precision(y)... keep (x, y)
    idx = np.linspace(0, len(a) - 1, min(n, len(a))).astype(int)
    return {"x": [round(float(v), 4) for v in a[idx]], "y": [round(float(v), 4) for v in b[idx]]}


# --------------------------------------------------------------------- main
def run(save: bool = True) -> dict:
    t0 = time.time()
    df = pd.read_csv(C.CLEAN_PATH)
    X_raw, y = df[C.RAW_FEATURES], df[C.TARGET]
    X = add_features(X_raw)[C.NUMERIC + C.CATEGORICAL + C.BINARY]

    imbalance = float((y == 0).sum() / (y == 1).sum())
    print(f"Rows: {len(df):,} | churn rate {y.mean():.2%} | imbalance {imbalance:.2f}:1 "
          "-> handled with class_weight + PR-AUC / threshold tuning")

    # 80:20 stratified split, then carve a validation set out of the training part
    X_tr_full, X_te, y_tr_full, y_te, idx_tr_full, idx_te = train_test_split(
        X, y, df.index, test_size=C.TEST_SIZE, stratify=y, random_state=C.RANDOM_STATE)
    X_tr, X_val, y_tr, y_val, idx_tr, idx_val = train_test_split(
        X_tr_full, y_tr_full, idx_tr_full, test_size=C.VAL_SIZE, stratify=y_tr_full,
        random_state=C.RANDOM_STATE)
    print(f"Split -> train {len(X_tr):,} | validation {len(X_val):,} | test {len(X_te):,}")

    fitted, val_proba, results = {}, {}, []
    for name, pipe in get_models().items():
        s = time.time()
        pipe.fit(X_tr, y_tr)
        fitted[name] = pipe
        val_proba[name] = pipe.predict_proba(X_val)[:, 1]
        m = evaluate(y_te, pipe.predict_proba(X_te)[:, 1], 0.5)
        m["model"] = name
        m["val_pr_auc"] = average_precision_score(y_val, val_proba[name])
        results.append(m)
        print(f"  {name:<20} test ROC-AUC {m['roc_auc']:.3f} | PR-AUC {m['pr_auc']:.3f} | "
              f"F1@0.5 {m['f1']:.3f} ({time.time() - s:.0f}s)")
    comparison = pd.DataFrame(results).set_index("model")

    # model selection on validation PR-AUC (minority-class metric), never on test
    best_name = comparison["val_pr_auc"].idxmax()
    best = fitted[best_name]
    print(f"Selected model: {best_name} (best validation PR-AUC)")

    # threshold optimisation on validation data
    biz = dict(C.BUSINESS)
    sweep = threshold_sweep(y_val, val_proba[best_name], biz)
    t_cost = float(sweep.loc[sweep["net_benefit_inr"].idxmax(), "threshold"])
    t_f1 = float(sweep.loc[sweep["f1"].idxmax(), "threshold"])
    cuts = risk_cutoffs(t_cost)

    # final, untouched test evaluation
    te_proba = best.predict_proba(X_te)[:, 1]
    test_default = evaluate(y_te, te_proba, 0.5)
    test_opt = evaluate(y_te, te_proba, t_cost)
    test_opt["net_benefit_inr"] = net_benefit(test_opt["tp"], test_opt["fp"], biz)
    test_default["net_benefit_inr"] = net_benefit(test_default["tp"], test_default["fp"], biz)
    print(f"Optimised threshold {t_cost:.2f} (F1-best {t_f1:.2f}) -> test recall "
          f"{test_opt['recall']:.3f}, precision {test_opt['precision']:.3f}, F1 {test_opt['f1']:.3f}")

    # drivers of churn: permutation importance on a validation sample (raw columns, model-agnostic)
    samp = X_val.sample(min(6000, len(X_val)), random_state=C.RANDOM_STATE)
    pi = permutation_importance(best, samp, y_val.loc[samp.index], scoring="average_precision",
                                n_repeats=5, random_state=C.RANDOM_STATE, n_jobs=-1)
    imp = (pd.DataFrame({"feature": X_val.columns, "importance": pi.importances_mean,
                         "std": pi.importances_std})
           .sort_values("importance", ascending=False).reset_index(drop=True))

    # customer-level risk report for every customer
    all_proba = best.predict_proba(X)[:, 1]
    split = pd.Series("train", index=df.index)
    split.loc[idx_val] = "validation"
    split.loc[idx_te] = "test"
    report = pd.DataFrame({
        "customer_id": df[C.ID_COL],
        "churn_probability": np.round(all_proba, 4),
        "predicted_churn": (all_proba >= t_cost).astype(int),
        "risk_category": assign_risk(all_proba, cuts),
        "dataset_split": split,
        "actual_churn_90d": y,
    })
    keep = ["age", "region", "employment_type", "app_plan", "risk_segment", "monthly_transactions",
            "average_balance_inr", "days_since_last_login", "failed_payments_6m",
            "support_tickets_6m", "has_savings_goal", "auto_save_enabled"]
    report = pd.concat([report, df[keep]], axis=1).sort_values("churn_probability", ascending=False)
    risk_mix = report["risk_category"].value_counts().to_dict()

    # reference values for what-if explanations in the app
    ref = {c: float(df[c].median()) for c in C.RAW_NUMERIC}
    ref.update({c: int(df[c].mode().iloc[0]) for c in C.RAW_BINARY})
    ref.update({c: str(df[c].mode().iloc[0]) for c in C.RAW_CATEGORICAL})

    meta = {
        "best_model": best_name,
        "split_sizes": {"train": len(X_tr), "validation": len(X_val), "test": len(X_te)},
        "churn_rate": float(y.mean()), "imbalance_ratio": imbalance,
        "model_comparison": comparison.reset_index().to_dict(orient="records"),
        "business_assumptions": biz,
        "thresholds": {"cost_optimal": t_cost, "f1_optimal": t_f1, "default": 0.5},
        "risk_cutoffs": cuts,
        "test_metrics_default_threshold": test_default,
        "test_metrics_optimised_threshold": test_opt,
        "feature_importance": imp.head(15).round(5).to_dict(orient="records"),
        "risk_mix": {k: int(v) for k, v in risk_mix.items()},
        "reference_values": ref,
        "categories": {c: sorted(df[c].unique().tolist()) for c in C.RAW_CATEGORICAL},
        "numeric_ranges": {c: [float(df[c].quantile(.001)), float(df[c].quantile(.999))]
                           for c in C.RAW_NUMERIC},
        "curves": {n: {"roc": _curve_points(y_te, fitted[n].predict_proba(X_te)[:, 1], "roc"),
                       "pr": _curve_points(y_te, fitted[n].predict_proba(X_te)[:, 1], "pr")}
                   for n in fitted},
    }

    if save:
        C.MODEL_PATH.parent.mkdir(exist_ok=True)
        C.REPORT_DIR.mkdir(exist_ok=True)
        joblib.dump(best, C.MODEL_PATH, compress=3)
        C.META_PATH.write_text(json.dumps(meta, indent=2))
        comparison.round(4).to_csv(C.REPORT_DIR / "model_comparison.csv")
        sweep.round(4).to_csv(C.REPORT_DIR / "threshold_analysis.csv", index=False)
        imp.round(5).to_csv(C.REPORT_DIR / "feature_importance.csv", index=False)
        report.to_csv(C.RISK_REPORT_PATH, index=False)
        print(f"Saved model, metadata and reports ({time.time() - t0:.0f}s total).")
    return meta


if __name__ == "__main__":
    run()
