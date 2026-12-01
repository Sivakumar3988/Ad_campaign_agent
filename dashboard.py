"""Streamlit dashboard.   Run:  streamlit run dashboard.py"""
import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from agent import run_agent
from db import Store
from evaluate import run_episode
from policies import POLICY_NAMES, get_policy

MODELS = Path(__file__).with_name("models")
COLORS = {"INCREASE_BUDGET": "#2e9e5b", "DECREASE_BUDGET": "#f0a030", "PAUSE": "#d64545", "KEEP": "#8a97a8"}
POLICY_LABEL = {"do_nothing": "Do nothing", "rules_baseline": "Rules (baseline)",
                "rules_tuned": "Rules (Optuna-tuned)", "q_learning": "Q-learning"}

st.set_page_config(page_title="Campaign Optimization Agent", page_icon="📈", layout="wide")
st.markdown("""<style>
div[data-testid="stMetric"]{background:#f6f8fb;border:1px solid #e3e8ef;border-radius:12px;padding:14px 16px}
h1{margin-bottom:0}</style>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("⚙️ Simulation")
    policy_name = st.selectbox("Policy", POLICY_NAMES, index=2, format_func=POLICY_LABEL.get)
    seed = st.number_input("Scenario seed", 0, 10_000, 7, help="Each seed is a different set of 20 campaigns")
    days = st.slider("Days to simulate", 7, 60, 30)
    use_llm = st.checkbox("LLM explanations", value=False, disabled=not os.getenv("OPENAI_API_KEY"),
                          help="Needs OPENAI_API_KEY; otherwise a template summary is used")
    run_clicked = st.button("▶ Run agent", type="primary", width="stretch")
    st.caption("The agent analyses metrics → decides → executes tool actions → evaluates profit → stores outcomes.")


@st.cache_data(show_spinner=False)
def compare_policies(seed: int, days: int) -> dict:
    return {n: run_episode(get_policy(n), seed, days)["daily_profit"] for n in POLICY_NAMES}


if run_clicked or "res" not in st.session_state:
    with st.spinner("Running LangGraph agent..."):
        store = Store()
        st.session_state.res = run_agent(get_policy(policy_name), int(seed), days, store, use_llm)
        st.session_state.decisions = store.decisions(st.session_state.res["run_id"])
        st.session_state.compare = compare_policies(int(seed), days)

res, dec, compare = st.session_state.res, st.session_state.decisions, st.session_state.compare

# ------------------------------------------------------------------ header + KPIs
st.title("📈 Campaign Optimization Agent")
st.caption(f"Policy **{POLICY_LABEL[res['policy']]}** · scenario seed {res['seed']} · {res['days']} simulated days "
           f"· run #{res['run_id']}")
k = st.columns(5)
k[0].metric("Total profit", f"${res['total_profit']:,.0f}")
k[1].metric("ROAS", f"{res['roas']:.2f}x")
k[2].metric("Ad spend", f"${res['total_spend']:,.0f}")
k[3].metric("Revenue", f"${res['total_revenue']:,.0f}")
k[4].metric("Active campaigns", f"{res['active_campaigns']} / 20")

tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "📋 Campaigns", "🧾 Decision log", "🏆 Benchmark & learning"])

# ------------------------------------------------------------------ overview
with tab1:
    fig = go.Figure()
    palette = {"do_nothing": "#b0b8c4", "rules_baseline": "#f0a030", "rules_tuned": "#2e7dd7", "q_learning": "#8e5bd9"}
    for n, daily in compare.items():
        cum = pd.Series(daily).cumsum()
        fig.add_trace(go.Scatter(x=list(range(1, len(cum) + 1)), y=cum, name=POLICY_LABEL[n], mode="lines",
                                 line=dict(color=palette[n], width=4 if n == res["policy"] else 2)))
    fig.update_layout(title="Cumulative profit by policy (same campaigns, same seed)", height=380,
                      xaxis_title="Day", yaxis_title="Profit ($)", margin=dict(t=50, b=10),
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")
    st.subheader("🗣️ Agent daily summaries")
    for line in res["explanations"][-5:][::-1]:
        st.markdown(f"- {line}")

# ------------------------------------------------------------------ campaigns
with tab2:
    busiest = int(dec[dec["action"] != "KEEP"].groupby("day").size().idxmax()) if (dec["action"] != "KEEP").any() else 1
    day_sel = st.slider("Day to inspect", 1, int(dec["day"].max()), busiest,
                        help="Defaults to the day where the agent took the most actions")
    last = dec[dec["day"] == day_sel].copy()
    last["_k"] = (last["action"] == "KEEP").astype(int)
    last = last.sort_values(["_k", "roas"], ascending=[True, False])
    st.subheader(f"Decisions on day {day_sel}")
    show = last[["campaign_id", "action", "reason", "budget", "spend", "revenue", "roas", "cpa", "ctr", "cvr"]]
    styled = (show.style.map(lambda v: f"background-color:{COLORS[v]}22;color:{COLORS[v]};font-weight:600"
                             if v in COLORS else "", subset=["action"])
              .format({"budget": "${:,.0f}", "spend": "${:,.0f}", "revenue": "${:,.0f}", "roas": "{:.2f}",
                       "cpa": "${:,.2f}", "ctr": "{:.2%}", "cvr": "{:.2%}"}))
    st.dataframe(styled, width="stretch", hide_index=True, height=420)
    sc = px.scatter(last[last["spend"] > 0], x="spend", y="roas", color="action", color_discrete_map=COLORS,
                    hover_name="campaign_id", size="budget", title="Spend vs ROAS (3-day window) - dashed line = break-even")
    sc.add_hline(y=1, line_dash="dash", line_color="#999")
    sc.update_layout(height=380, margin=dict(t=50))
    st.plotly_chart(sc, width="stretch")

# ------------------------------------------------------------------ decision log
with tab3:
    mix = dec.groupby(["day", "action"]).size().reset_index(name="count")
    bar = px.bar(mix, x="day", y="count", color="action", color_discrete_map=COLORS,
                 title="Actions taken per day")
    bar.update_layout(height=340, margin=dict(t=50))
    st.plotly_chart(bar, width="stretch")
    f1, f2 = st.columns(2)
    acts = f1.multiselect("Action", list(COLORS), default=["INCREASE_BUDGET", "DECREASE_BUDGET", "PAUSE"])
    camp = f2.multiselect("Campaign", sorted(dec["campaign_id"].unique()))
    view = dec[dec["action"].isin(acts)]
    if camp:
        view = view[view["campaign_id"].isin(camp)]
    st.dataframe(view[["day", "campaign_id", "action", "reason", "roas", "budget", "outcome_profit"]]
                 .rename(columns={"outcome_profit": "next_day_profit"}).round(2),
                 width="stretch", hide_index=True, height=360)

# ------------------------------------------------------------------ benchmark
with tab4:
    bf = MODELS / "benchmark.json"
    c1, c2 = st.columns([5, 4])
    if bf.exists():
        b = pd.DataFrame(json.loads(bf.read_text()))
        b["label"] = b["policy"].map(POLICY_LABEL)
        fig = px.bar(b, x="label", y="mean_profit", color="policy", color_discrete_map=palette,
                     error_y="std_profit", title="Mean profit on 20 held-out scenarios (30 days)")
        fig.update_layout(showlegend=False, height=380, xaxis_title="", yaxis_title="Profit ($)", margin=dict(t=50))
        c1.plotly_chart(fig, width="stretch")
        base = b.loc[b.policy == "rules_baseline", "mean_profit"].iloc[0]
        b["vs_baseline"] = (b["mean_profit"] / base - 1).map("{:+.1%}".format)
        c2.markdown("##### Lift vs hand-set rules")
        c2.dataframe(b[["label", "mean_profit", "mean_roas", "vs_baseline"]].round(1)
                     .rename(columns={"label": "policy"}), hide_index=True, width="stretch")
    tf = MODELS / "best_thresholds.json"
    if tf.exists():
        t = json.loads(tf.read_text())
        st.markdown("##### Thresholds: hand-set vs Optuna-tuned")
        st.dataframe(pd.DataFrame({"parameter": ["pause_roas", "decrease_roas", "increase_roas", "min_clicks"],
                                   "baseline": [0.8, 1.5, 3.0, 200],
                                   "tuned": [round(t[k], 2) for k in ("pause_roas", "decrease_roas",
                                                                      "increase_roas", "min_clicks")]}),
                     hide_index=True, width="stretch")
    ao = Store().action_outcomes()
    if not ao.empty:
        st.markdown("##### 🧠 Learning from stored history: average next-day profit per action")
        fa = px.bar(ao, x="action", y="avg_profit", color="action", color_discrete_map=COLORS, text="n")
        fa.update_layout(showlegend=False, height=300, margin=dict(t=10))
        fa.update_traces(texttemplate="n=%{text}", textposition="outside")
        st.plotly_chart(fa, width="stretch")
        st.caption("Descriptive only, not causal: good campaigns are the ones that get scaled, so INCREASE looks great "
                   "by selection. Separating action effect from selection is exactly why bandits / RL are used.")
