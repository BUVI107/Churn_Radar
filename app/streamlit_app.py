"""FinTech Savings Account Churn Predictor - Streamlit dashboard.

    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from churn import config as C
from churn import inference as inf
from churn.modeling import net_benefit

P = C.PALETTE
LOGO_PATH = C.ROOT / "assets" / "churn_radar_app_icon.png"
st.set_page_config(page_title="Churn Radar | FinTech Savings",
                   page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "📡",
                   layout="wide")

# ------------------------------------------------------------------ styling
st.markdown(f"""
<style>
.block-container {{padding-top: 1.6rem; max-width: 1250px;}}
h1, h2, h3, h4 {{color: {P['primary']} !important; letter-spacing: -0.01em;}}
[data-testid="stSidebar"] {{background: {P['rose']};}}
[data-testid="stSidebar"] * {{color: {P['ink']};}}
.kpi {{background: {P['blush']}; border: 1px solid {P['rose']}; border-left: 5px solid {P['primary']};
      border-radius: 10px; padding: 14px 16px; height: 100%;}}
.kpi .l {{font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; color: {P['primary']};}}
.kpi .v {{font-size: 1.7rem; font-weight: 700; color: {P['ink']}; line-height: 1.25;}}
.kpi .s {{font-size: .8rem; color: {P['ink']}; opacity: .75;}}
.card {{background: {P['blush']}; border: 1px solid {P['rose']}; border-radius: 12px; padding: 16px 18px;}}
.badge {{display: inline-block; padding: 6px 18px; border-radius: 999px; font-weight: 700; color: white;
        font-size: 1.05rem;}}
.hero {{background: linear-gradient(120deg, {P['primary']}, {P['dark']}); color: {P['cream']};
       padding: 22px 26px; border-radius: 14px; margin-bottom: 18px;}}
.hero h1 {{color: {P['cream']} !important; margin: 0; font-size: 1.9rem;}}
.hero p {{margin: 4px 0 0; opacity: .9;}}
div[data-testid="stMetric"] {{background: {P['blush']}; border-radius: 10px; padding: 10px 14px;}}
.stButton>button, .stDownloadButton>button, [data-testid="stFormSubmitButton"] button {{background: {P['primary']}; color: white; border: 0;
      border-radius: 8px; padding: .5rem 1.2rem;}}
.stButton>button:hover, .stDownloadButton>button:hover, [data-testid="stFormSubmitButton"] button:hover {{background: {P['dark']}; color: white;}}
</style>
""", unsafe_allow_html=True)


def style_fig(fig, height=360):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=45, b=10), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=P["cream"], font=dict(color=P["ink"]), title_font=dict(color=P["primary"], size=16),
        colorway=[P["primary"], P["mid"], P["teal"], P["light"], P["dark"]],
        legend=dict(bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(gridcolor=P["rose"], zeroline=False)
    fig.update_yaxes(gridcolor=P["rose"], zeroline=False)
    return fig


def kpi(label, value, sub=""):
    return f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>'


def inr(x):
    return f"₹{x:,.0f}" if abs(x) < 1e5 else (f"₹{x / 1e5:,.1f} L" if abs(x) < 1e7 else f"₹{x / 1e7:,.2f} Cr")


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner=False)
def load_data():
    return pd.read_csv(C.CLEAN_PATH), pd.read_csv(C.RISK_REPORT_PATH)


@st.cache_data(show_spinner=False)
def load_sweep():
    return pd.read_csv(C.REPORT_DIR / "threshold_analysis.csv")


@st.cache_data(show_spinner=False)
def load_cleaning_report():
    import json
    return json.loads(C.CLEAN_REPORT_PATH.read_text())


if not (C.MODEL_PATH.exists() and C.CLEAN_PATH.exists()):
    st.error("Model artifacts not found. Run `python run_pipeline.py` first.")
    st.stop()

data, risk = load_data()
model, meta = inf.load_artifacts()
cuts = meta["risk_cutoffs"]
tm = meta["test_metrics_optimised_threshold"]

# ------------------------------------------------------------------ sidebar
if LOGO_PATH.exists():
    st.sidebar.image(str(LOGO_PATH), width=118)
st.sidebar.markdown("## Churn Radar")
st.sidebar.caption("FinTech savings-account dormancy & 90-day churn prediction")
page = st.sidebar.radio("Navigate", ["Dashboard", "Predict a Customer", "Explore the Data",
                                     "Model Performance", "Risk Report", "Insights & Actions"],
                        label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Model:** {meta['best_model']}  \n**Customers:** {len(data):,}  \n"
                    f"**Campaign threshold:** {meta['thresholds']['cost_optimal']:.0%}  \n**High-risk from:** {cuts['high']:.0%}")


def hero(title, sub):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)


# ================================================================== DASHBOARD
if page == "Dashboard":
    hero("Customer churn at a glance", "Who is likely to go dormant in the next 90 days, and what it is worth to act.")
    mix = risk["risk_category"].value_counts()
    high_n = int(mix.get("High", 0))
    c = st.columns(5)
    c[0].markdown(kpi("Customers", f"{len(data):,}", "after cleaning"), unsafe_allow_html=True)
    c[1].markdown(kpi("Churn rate", f"{data[C.TARGET].mean():.1%}", "within 90 days"), unsafe_allow_html=True)
    c[2].markdown(kpi("High-risk customers", f"{high_n:,}", f"{high_n / len(risk):.1%} of base"), unsafe_allow_html=True)
    c[3].markdown(kpi("ROC-AUC (test)", f"{meta['test_metrics_default_threshold']['roc_auc']:.3f}",
                      meta["best_model"]), unsafe_allow_html=True)
    c[4].markdown(kpi("Recall @ threshold", f"{tm['recall']:.1%}", f"precision {tm['precision']:.1%}"), unsafe_allow_html=True)
    st.write("")

    l, r = st.columns(2)
    fig = go.Figure(go.Pie(labels=mix.index, values=mix.values, hole=.58, sort=False,
                           marker=dict(colors=[C.RISK_COLORS[k] for k in mix.index]),
                           textinfo="label+percent"))
    fig.update_layout(title="Customers by risk category", showlegend=False)
    l.plotly_chart(style_fig(fig), width="stretch")

    by_risk = risk.groupby("risk_category")["churn_probability"].mean().reindex(C.RISK_LABELS) * 100
    fig = go.Figure(go.Bar(x=by_risk.index, y=by_risk.values, marker_color=[C.RISK_COLORS[k] for k in by_risk.index],
                           text=[f"{v:.1f}%" for v in by_risk.values], textposition="outside"))
    fig.update_layout(title="Average predicted churn probability by risk band", yaxis_title="%")
    r.plotly_chart(style_fig(fig), width="stretch")

    l, r = st.columns(2)
    imp = pd.DataFrame(meta["feature_importance"]).head(10).iloc[::-1]
    fig = go.Figure(go.Bar(x=imp["importance"], y=imp["feature"], orientation="h", marker_color=P["primary"]))
    fig.update_layout(title="Top churn drivers (permutation importance, PR-AUC drop)")
    l.plotly_chart(style_fig(fig), width="stretch")

    plan = data.groupby("app_plan")[C.TARGET].mean().mul(100).sort_values()
    fig = go.Figure(go.Bar(x=plan.values, y=plan.index, orientation="h", marker_color=P["mid"],
                           text=[f"{v:.1f}%" for v in plan.values], textposition="outside"))
    fig.update_layout(title="Churn rate by app plan", xaxis_title="%", xaxis_range=[0, plan.max() * 1.25])
    r.plotly_chart(style_fig(fig), width="stretch")

    biz = meta["business_assumptions"]
    st.markdown(f"""<div class="card"><b>Business value (test set, {meta['split_sizes']['test']:,} customers):</b>
    flagging at the {meta['thresholds']['cost_optimal']:.0%} threshold catches <b>{tm['tp']:,}</b> of
    <b>{tm['tp'] + tm['fn']:,}</b> churners. With a campaign cost of {inr(biz['campaign_cost_inr'])}, customer value of
    {inr(biz['customer_value_inr'])} and a {biz['retention_success_rate']:.0%} save-rate, expected net benefit is
    <b>{inr(tm['net_benefit_inr'])}</b>.</div>""", unsafe_allow_html=True)

# ================================================================== PREDICT
elif page == "Predict a Customer":
    hero("Predict a customer's churn risk", "Enter the customer details to get a 90-day churn probability, risk band and next actions.")
    cat = meta["categories"]
    ref = meta["reference_values"]
    rng = meta["numeric_ranges"]
    with st.form("customer"):
        a, b, c3 = st.columns(3)
        age = a.number_input("Age", 18, 100, int(ref["age"]))
        region = b.selectbox("Region", cat["region"], index=cat["region"].index(ref["region"]))
        emp = c3.selectbox("Employment type", cat["employment_type"], index=cat["employment_type"].index(ref["employment_type"]))
        income = a.number_input("Annual income (₹)", 10_000, 50_000_000, int(ref["annual_income_inr"]), step=10_000)
        tenure = b.number_input("Account tenure (months)", 0, 600, int(ref["account_tenure_months"]))
        plan = c3.selectbox("App plan", cat["app_plan"], index=cat["app_plan"].index(ref["app_plan"]))
        seg = a.selectbox("Risk segment", cat["risk_segment"], index=cat["risk_segment"].index(ref["risk_segment"]))
        txn = b.number_input("Monthly transactions", 0, 500, int(ref["monthly_transactions"]))
        spend = c3.number_input("Monthly spend (₹)", 0, 10_000_000, int(ref["monthly_spend_inr"]), step=500)
        bal = a.number_input("Average balance (₹)", 0, 100_000_000, int(ref["average_balance_inr"]), step=1000)
        failed = b.number_input("Failed payments (6m)", 0, 100, int(ref["failed_payments_6m"]))
        tickets = c3.number_input("Support tickets (6m)", 0, 100, int(ref["support_tickets_6m"]))
        login = a.number_input("Days since last login", 0, 3650, int(ref["days_since_last_login"]))
        goal = b.selectbox("Has savings goal", ["Yes", "No"], index=0 if ref["has_savings_goal"] else 1)
        auto = c3.selectbox("Auto-save enabled", ["Yes", "No"], index=0 if ref["auto_save_enabled"] else 1)
        go_btn = st.form_submit_button("Predict churn risk")

    if go_btn:
        row = {"age": age, "region": region, "employment_type": emp, "annual_income_inr": income,
               "account_tenure_months": tenure, "app_plan": plan, "risk_segment": seg,
               "monthly_transactions": txn, "monthly_spend_inr": spend, "average_balance_inr": bal,
               "failed_payments_6m": failed, "support_tickets_6m": tickets, "days_since_last_login": login,
               "has_savings_goal": int(goal == "Yes"), "auto_save_enabled": int(auto == "Yes")}
        prob = float(inf.predict_proba(pd.DataFrame([row]))[0])
        band = str(inf.score(pd.DataFrame([row])).loc[0, "risk_category"])

        l, r = st.columns([1, 1.2])
        with l:
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=prob * 100, number=dict(suffix="%", font=dict(color=P["ink"])),
                title=dict(text="90-day churn probability", font=dict(color=P["primary"])),
                gauge=dict(axis=dict(range=[0, 100], tickcolor=P["ink"]), bar=dict(color=P["ink"], thickness=.25),
                           bgcolor=P["cream"],
                           steps=[dict(range=[0, cuts["medium"] * 100], color=C.RISK_COLORS["Low"]),
                                  dict(range=[cuts["medium"] * 100, cuts["high"] * 100], color=C.RISK_COLORS["Medium"]),
                                  dict(range=[cuts["high"] * 100, 100], color=C.RISK_COLORS["High"])])))
            st.plotly_chart(style_fig(fig, 300), width="stretch")
            st.markdown(f'<span class="badge" style="background:{C.RISK_COLORS[band] if band != "Low" else P["mid"]}">'
                        f'{band} risk</span>', unsafe_allow_html=True)
            st.write("")
            st.info(inf.RISK_ACTIONS[band])
        with r:
            exp = inf.explain_customer(row)
            st.markdown("#### What is driving this score?")
            if exp.empty:
                st.write("This customer matches the typical profile on every input.")
            else:
                plot = exp.iloc[::-1]
                fig = go.Figure(go.Bar(
                    x=plot["impact"] * 100, y=plot["feature"], orientation="h",
                    marker_color=[P["dark"] if v > 0 else P["teal"] for v in plot["impact"]],
                    text=[f"{v * 100:+.1f} pts" for v in plot["impact"]], textposition="outside"))
                fig.update_layout(title="Change in churn probability vs a typical customer",
                                  xaxis_title="percentage points (dark = raises risk, teal = lowers risk)",
                                  xaxis_range=[min(0, plot["impact"].min() * 130) - 4, max(0, plot["impact"].max() * 130) + 12])
                st.plotly_chart(style_fig(fig, 320), width="stretch")
                raising = exp[exp["impact"] > 0.005]
                if band != "Low" and not raising.empty:
                    st.markdown("#### Suggested retention actions")
                    for f in raising["feature"].head(3):
                        st.markdown(f"- **{f}** → {inf.PLAYBOOK.get(f, 'Review this customer manually.')}")

# ================================================================== EXPLORE
elif page == "Explore the Data":
    hero("Explore customer behaviour", "Compare churned and retained customers across demographics, balances and engagement.")
    t1, t2, t3, t4 = st.tabs(["Churn by segment", "Distributions", "Correlations", "Data quality"])
    with t1:
        dims = C.RAW_CATEGORICAL + C.RAW_BINARY
        d = st.selectbox("Segment by", dims)
        g = data.groupby(d)[C.TARGET].agg(["mean", "size"]).reset_index()
        g["mean"] *= 100
        fig = go.Figure(go.Bar(x=g[d].astype(str), y=g["mean"], marker_color=P["primary"],
                               text=[f"{v:.1f}%" for v in g["mean"]], textposition="outside",
                               customdata=g["size"], hovertemplate="%{x}<br>churn %{y:.1f}%<br>n=%{customdata:,}<extra></extra>"))
        fig.add_hline(y=data[C.TARGET].mean() * 100, line_dash="dash", line_color=P["dark"],
                      annotation_text="overall")
        fig.update_layout(title=f"Churn rate by {d}", yaxis_title="churn %")
        st.plotly_chart(style_fig(fig, 400), width="stretch")
    with t2:
        col = st.selectbox("Numeric feature", C.RAW_NUMERIC, index=C.RAW_NUMERIC.index("days_since_last_login"))
        hi = data[col].quantile(.99)
        fig = go.Figure()
        for k, name, colr in [(0, "Retained", P["light"]), (1, "Churned", P["primary"])]:
            fig.add_histogram(x=data.loc[data[C.TARGET] == k, col].clip(upper=hi), name=name,
                              marker_color=colr, opacity=.75, histnorm="probability density", nbinsx=40)
        fig.update_layout(barmode="overlay", title=f"{col}: churned vs retained (clipped at 99th pct)")
        st.plotly_chart(style_fig(fig, 400), width="stretch")
        s = data.groupby(C.TARGET)[col].describe()[["mean", "50%", "std"]].rename(index={0: "Retained", 1: "Churned"})
        st.dataframe(s.round(2), width="stretch")
    with t3:
        cols = C.RAW_NUMERIC + C.RAW_BINARY + [C.TARGET]
        corr = data[cols].corr().round(2)
        fig = go.Figure(go.Heatmap(z=corr.values, x=cols, y=cols, zmin=-1, zmax=1, text=corr.values,
                                   texttemplate="%{text}", textfont=dict(size=9),
                                   colorscale=[[0, P["teal"]], [.5, P["cream"]], [1, P["primary"]]]))
        fig.update_layout(title="Correlation matrix")
        st.plotly_chart(style_fig(fig, 620), width="stretch")
    with t4:
        rep = load_cleaning_report()
        a, b, c3, d4 = st.columns(4)
        a.metric("Raw rows", f"{rep['raw_rows']:,}")
        b.metric("Duplicates removed", f"{rep['exact_duplicate_rows']:,}")
        c3.metric("Invalid values nulled", f"{sum(rep['invalid_values_set_to_null'].values()):,}")
        d4.metric("Clean rows", f"{rep['clean_rows']:,}")
        out = pd.DataFrame(rep["outliers"]).T[["flagged_1.5xIQR", "pct_flagged", "capped"]]
        st.markdown("**Outliers (IQR rule)** - detected at 1.5×IQR, extreme values beyond 3×IQR capped")
        st.dataframe(out, width="stretch")
        st.markdown("**Missing values filled** - " + rep["imputation_method"])
        st.json(rep["missing_before_imputation"], expanded=False)

# ================================================================== MODEL PERFORMANCE
elif page == "Model Performance":
    hero("Model performance", "Three classifiers compared on a held-out 20% test set; threshold tuned on validation data.")
    comp = pd.DataFrame(meta["model_comparison"]).set_index("model")
    cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    st.markdown(f"**Selected model: {meta['best_model']}** (highest validation PR-AUC). Metrics below at the default 0.5 cut-off.")
    st.dataframe(comp[cols].style.format("{:.3f}").highlight_max(axis=0, color=P["rose"]), width="stretch")

    l, r = st.columns(2)
    for holder, kind, title, xl, yl in [(l, "roc", "ROC curves", "False positive rate", "True positive rate"),
                                       (r, "pr", "Precision-recall curves", "Recall", "Precision")]:
        fig = go.Figure()
        for (n, cv), colr in zip(meta["curves"].items(), [P["primary"], P["mid"], P["teal"]]):
            fig.add_scatter(x=cv[kind]["x"], y=cv[kind]["y"], name=n, mode="lines", line=dict(color=colr, width=2.5))
        if kind == "roc":
            fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color=P["ink"]), name="Chance")
        fig.update_layout(title=title, xaxis_title=xl, yaxis_title=yl)
        holder.plotly_chart(style_fig(fig, 380), width="stretch")

    st.markdown("### Threshold optimisation")
    st.caption("Slide the business assumptions to see where the profit-maximising threshold lands (computed on validation data).")
    b0 = meta["business_assumptions"]
    s1, s2, s3 = st.columns(3)
    value = s1.slider("Value of retaining a customer (₹)", 500, 20_000, int(b0["customer_value_inr"]), 250)
    cost = s2.slider("Cost per campaign contact (₹)", 10, 1_000, int(b0["campaign_cost_inr"]), 10)
    succ = s3.slider("Retention success rate", 0.05, 0.9, float(b0["retention_success_rate"]), 0.05)
    sweep = load_sweep().copy()
    biz = {"customer_value_inr": value, "campaign_cost_inr": cost, "retention_success_rate": succ}
    sweep["net"] = [net_benefit(t, f, biz) for t, f in zip(sweep["tp"], sweep["fp"])]
    best_t = float(sweep.loc[sweep["net"].idxmax(), "threshold"])

    l, r = st.columns(2)
    fig = go.Figure()
    for k, colr in [("precision", P["primary"]), ("recall", P["mid"]), ("f1", P["teal"])]:
        fig.add_scatter(x=sweep["threshold"], y=sweep[k], name=k, line=dict(color=colr, width=2.5))
    fig.add_vline(x=best_t, line_dash="dash", line_color=P["dark"], annotation_text=f"optimal {best_t:.2f}")
    fig.update_layout(title="Precision / recall / F1 vs threshold", xaxis_title="threshold")
    l.plotly_chart(style_fig(fig, 360), width="stretch")
    fig = go.Figure(go.Scatter(x=sweep["threshold"], y=sweep["net"], fill="tozeroy", line=dict(color=P["primary"], width=2.5),
                               fillcolor="rgba(125,90,90,.25)"))
    fig.add_vline(x=best_t, line_dash="dash", line_color=P["dark"])
    fig.update_layout(title="Expected net benefit vs threshold (validation set, ₹)", xaxis_title="threshold")
    r.plotly_chart(style_fig(fig, 360), width="stretch")

    st.markdown("### Confusion matrix on the test set")
    choice = st.radio("Threshold", [f"Optimised ({meta['thresholds']['cost_optimal']:.2f})", "Default (0.50)"], horizontal=True)
    m = meta["test_metrics_optimised_threshold"] if choice.startswith("Optimised") else meta["test_metrics_default_threshold"]
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig = go.Figure(go.Heatmap(z=cm, x=["Predicted retained", "Predicted churn"], y=["Actual retained", "Actual churn"],
                               text=[[f"{v:,}" for v in row] for row in cm], texttemplate="%{text}", textfont=dict(size=18),
                               colorscale=[[0, P["blush"]], [1, P["primary"]]], showscale=False))
    fig.update_yaxes(autorange="reversed")
    l, r = st.columns([1.2, 1])
    l.plotly_chart(style_fig(fig, 340), width="stretch")
    r.metric("Precision", f"{m['precision']:.1%}")
    r.metric("Recall", f"{m['recall']:.1%}")
    r.metric("F1-score", f"{m['f1']:.3f}")

# ================================================================== RISK REPORT
elif page == "Risk Report":
    hero("Customer risk report", "Filter the at-risk base, export it, or score a new customer file.")
    t1, t2 = st.tabs(["Risk register", "Score a new file"])
    with t1:
        f1, f2, f3 = st.columns(3)
        bands = f1.multiselect("Risk category", C.RISK_LABELS, default=["High"])
        plans = f2.multiselect("App plan", sorted(risk["app_plan"].unique()), default=sorted(risk["app_plan"].unique()))
        regions = f3.multiselect("Region", sorted(risk["region"].unique()), default=sorted(risk["region"].unique()))
        view = risk[risk["risk_category"].isin(bands) & risk["app_plan"].isin(plans) & risk["region"].isin(regions)]
        st.caption("Note: the 'train' rows were seen by the model during fitting; use 'test' rows for an unbiased view.")
        splits = st.multiselect("Dataset split", ["train", "validation", "test"], default=["train", "validation", "test"])
        view = view[view["dataset_split"].isin(splits)]
        st.markdown(f"**{len(view):,} customers** · average churn probability **{view['churn_probability'].mean():.1%}**"
                    if len(view) else "No customers match the filters.")
        st.dataframe(view.head(1000), width="stretch", height=420,
                     column_config={"churn_probability": st.column_config.ProgressColumn(
                         "churn_probability", min_value=0, max_value=1, format="%.2f")})
        st.download_button("Download filtered report (CSV)", view.to_csv(index=False).encode(),
                           "churn_risk_report_filtered.csv", "text/csv")
        st.download_button("Download full report (CSV)", risk.to_csv(index=False).encode(),
                           "churn_risk_report.csv", "text/csv")
    with t2:
        st.write("Upload a CSV with these columns: " + ", ".join(f"`{c}`" for c in C.RAW_FEATURES))
        up = st.file_uploader("Customer CSV", type="csv")
        if up is not None:
            try:
                new = pd.read_csv(up)
                scored = inf.score(new)
                st.success(f"Scored {len(scored):,} customers.")
                st.dataframe(scored.sort_values("churn_probability", ascending=False).head(500), width="stretch")
                st.download_button("Download scored file", scored.to_csv(index=False).encode(), "scored_customers.csv", "text/csv")
            except Exception as exc:
                st.error(f"Could not score file: {exc}")

# ================================================================== INSIGHTS
else:
    hero("Insights & retention playbook", "What drives churn, who needs attention first, and what to do about it.")
    inact = data.assign(g=pd.cut(data["days_since_last_login"], [-1, 7, 30, 60, 10_000],
                                 labels=["0-7 d", "8-30 d", "31-60 d", "60+ d"])).groupby("g", observed=True)[C.TARGET].mean() * 100
    seg = (data.groupby(["app_plan", "region"])[C.TARGET].agg(["mean", "size"]).reset_index()
           .rename(columns={"mean": "churn_rate", "size": "customers"}).sort_values("churn_rate", ascending=False))
    seg["churn_rate"] = (seg["churn_rate"] * 100).round(1)
    goal = data.groupby("has_savings_goal")[C.TARGET].mean() * 100
    auto = data.groupby("auto_save_enabled")[C.TARGET].mean() * 100
    top = [d["feature"] for d in meta["feature_importance"][:5]]

    l, r = st.columns(2)
    with l:
        st.markdown("### Key findings")
        st.markdown(f"""
- **Inactivity is the loudest signal.** Churn climbs from **{inact.iloc[0]:.0f}%** (logged in within a week) to **{inact.iloc[-1]:.0f}%** (60+ days away).
- **Sticky features retain customers.** Savings goal: **{goal.get(1, 0):.0f}%** churn vs **{goal.get(0, 0):.0f}%** without. Auto-save: **{auto.get(1, 0):.0f}%** vs **{auto.get(0, 0):.0f}%**.
- **Top model drivers:** {', '.join(f'`{t}`' for t in top)}.
- **Highest-churn segment:** {seg.iloc[0]['app_plan']} plan in {seg.iloc[0]['region']} ({seg.iloc[0]['churn_rate']}%, {int(seg.iloc[0]['customers']):,} customers).
- **Class imbalance** of {meta['imbalance_ratio']:.1f}:1 means PR-AUC and a tuned threshold matter more than accuracy.
""")
    with r:
        fig = go.Figure(go.Bar(x=inact.index.astype(str), y=inact.values, marker_color=P["primary"],
                               text=[f"{v:.1f}%" for v in inact.values], textposition="outside"))
        fig.update_layout(title="Churn rate by days since last login", yaxis_title="%")
        st.plotly_chart(style_fig(fig, 320), width="stretch")

    st.markdown("### Campaigns by risk level")
    mix = risk["risk_category"].value_counts()
    c = st.columns(3)
    for col, band, title in zip(c, ["High", "Medium", "Low"], ["Rescue", "Re-engage", "Reward"]):
        col.markdown(f'<div class="card"><h4 style="margin-top:0">{title} · {band}</h4>'
                     f'<b>{int(mix.get(band, 0)):,}</b> customers<br><span style="font-size:.9rem">{inf.RISK_ACTIONS[band]}</span></div>',
                     unsafe_allow_html=True)

    st.markdown("### Personalised retention strategies")
    st.dataframe(pd.DataFrame({"If this is high": list(inf.PLAYBOOK.keys()), "Do this": list(inf.PLAYBOOK.values())}),
                 width="stretch", hide_index=True)

    st.markdown("### Segments needing immediate attention")
    st.dataframe(seg.head(8), width="stretch", hide_index=True)

    st.markdown("### Conclusion")
    comp = pd.DataFrame(meta["model_comparison"]).set_index("model")
    st.markdown(f"""
**{meta['best_model']}** was selected (validation PR-AUC {comp.loc[meta['best_model'], 'val_pr_auc']:.3f}; test ROC-AUC
{comp.loc[meta['best_model'], 'roc_auc']:.3f}). At the business-optimised threshold of {meta['thresholds']['cost_optimal']:.0%}
it recovers {tm['recall']:.0%} of churners, letting the retention team act weeks before customers go dormant.
""")
