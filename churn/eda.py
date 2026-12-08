"""Stage 2 - exploratory data analysis. Saves figures + a JSON of key findings.

    python -m churn.eda
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from . import config as C

P = C.PALETTE
CHURN_COLORS = {0: P["light"], 1: P["primary"]}


def _style():
    plt.rcParams.update({
        "figure.facecolor": P["cream"], "axes.facecolor": P["cream"], "savefig.facecolor": P["cream"],
        "axes.edgecolor": P["primary"], "axes.labelcolor": P["ink"], "text.color": P["ink"],
        "xtick.color": P["ink"], "ytick.color": P["ink"], "axes.spines.top": False,
        "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlecolor": P["primary"],
        "font.size": 10, "axes.grid": True, "grid.color": P["rose"], "grid.linewidth": .7,
    })


def _save(fig, name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / name, dpi=140)
    plt.close(fig)


def run(df: pd.DataFrame | None = None) -> dict:
    _style()
    df = pd.read_csv(C.CLEAN_PATH) if df is None else df
    y = C.TARGET
    insights = {"rows": len(df), "churn_rate_pct": round(100 * df[y].mean(), 2)}

    # 1. target distribution
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df[y].value_counts().sort_index()
    ax.bar(["Retained", "Churned"], counts.values, color=[P["light"], P["primary"]])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}\n({100 * v / len(df):.1f}%)", ha="center", va="bottom")
    ax.set_title("Customer churn within 90 days"); ax.set_ylim(0, counts.max() * 1.18)
    _save(fig, "01_churn_distribution.png")
    insights["imbalance_ratio"] = round(counts[0] / counts[1], 2)

    # 2. churn rate by categorical features
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    cat_rates = {}
    for ax, col in zip(axes.ravel(), C.RAW_CATEGORICAL + C.RAW_BINARY):
        r = df.groupby(col)[y].mean().mul(100).sort_values()
        cat_rates[col] = {str(k): round(v, 2) for k, v in r.items()}
        ax.barh(r.index.astype(str), r.values, color=P["primary"])
        ax.axvline(100 * df[y].mean(), color=P["dark"], ls="--", lw=1)
        for i, v in enumerate(r.values):
            ax.text(v, i, f" {v:.1f}%", va="center", fontsize=9)
        ax.set_title(f"Churn rate by {col}"); ax.set_xlim(0, r.max() * 1.25)
    _save(fig, "02_churn_by_category.png")
    insights["churn_rate_by_category"] = cat_rates

    # 3. numeric distributions: churned vs retained
    feats = ["days_since_last_login", "monthly_transactions", "account_tenure_months",
             "average_balance_inr", "failed_payments_6m", "support_tickets_6m"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, col in zip(axes.ravel(), feats):
        hi = df[col].quantile(.99)
        for k, lab in [(0, "Retained"), (1, "Churned")]:
            ax.hist(df.loc[df[y] == k, col].clip(upper=hi), bins=30, alpha=.7, density=True,
                    color=CHURN_COLORS[k], label=lab)
        ax.set_title(col); ax.legend(frameon=False)
    _save(fig, "03_numeric_distributions.png")

    # 4. churn rate by behaviour buckets
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    buckets = {
        "days_since_last_login": [-1, 3, 7, 14, 30, 60, 10_000],
        "monthly_transactions": [-1, 3, 6, 10, 15, 25, 10_000],
        "account_tenure_months": [-1, 6, 12, 24, 48, 10_000],
    }
    trend = {}
    for ax, (col, bins) in zip(axes, buckets.items()):
        b = pd.cut(df[col], bins)
        r = df.groupby(b, observed=True)[y].mean().mul(100)
        labels = [f"{int(i.left) + 1}-{int(i.right)}" if i.right < 10_000 else f"{int(i.left) + 1}+"
                  for i in r.index]
        ax.plot(labels, r.values, marker="o", color=P["primary"], lw=2)
        ax.set_title(f"Churn rate vs {col}"); ax.set_ylabel("churn %")
        ax.tick_params(axis="x", rotation=30)
        trend[col] = {l: round(v, 2) for l, v in zip(labels, r.values)}
    _save(fig, "04_churn_vs_behaviour.png")
    insights["churn_rate_by_bucket"] = trend

    # 5. correlation heatmap
    num = C.RAW_NUMERIC + C.RAW_BINARY + [y]
    corr = df[num].corr()
    cmap = LinearSegmentedColormap.from_list("rose_teal", [P["teal"], P["cream"], P["primary"]])
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(num)), num, rotation=60, ha="right"); ax.set_yticks(range(len(num)), num)
    ax.grid(False)
    for i in range(len(num)):
        for j in range(len(num)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color=P["ink"] if abs(corr.iloc[i, j]) < .6 else "white")
    fig.colorbar(im, ax=ax, shrink=.8); ax.set_title("Correlation matrix")
    _save(fig, "05_correlation_heatmap.png")
    tc = corr[y].drop(y).sort_values(key=abs, ascending=False)
    insights["target_correlations"] = {k: round(v, 3) for k, v in tc.items()}

    # 6. spend / balance by churn (boxplots)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, col in zip(axes, ["monthly_spend_inr", "average_balance_inr", "annual_income_inr"]):
        data = [df.loc[df[y] == k, col] for k in (0, 1)]
        bp = ax.boxplot(data, tick_labels=["Retained", "Churned"], patch_artist=True, showfliers=False)
        for patch, k in zip(bp["boxes"], (0, 1)):
            patch.set_facecolor(CHURN_COLORS[k])
        for m in bp["medians"]:
            m.set_color(P["ink"])
        ax.set_title(col)
    _save(fig, "06_money_by_churn.png")

    insights["churned_vs_retained_means"] = {
        col: {"retained": round(df.loc[df[y] == 0, col].mean(), 2),
              "churned": round(df.loc[df[y] == 1, col].mean(), 2)} for col in C.RAW_NUMERIC}
    C.REPORT_DIR.mkdir(exist_ok=True)
    C.EDA_INSIGHTS_PATH.write_text(json.dumps(insights, indent=2))
    print(f"EDA complete: 6 figures in {C.FIG_DIR}")
    return insights


if __name__ == "__main__":
    run()
