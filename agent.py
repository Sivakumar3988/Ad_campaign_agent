"""LangGraph agent: analyze -> decide -> explain -> execute -> evaluate -> store -> (loop)."""
from typing import TypedDict
import warnings

import numpy as np
from langgraph.graph import END, START, StateGraph

import llm
from simulator import CampaignSimulator
from tools import CampaignTools

warnings.filterwarnings("ignore", message=".*allowed_objects.*")


class AgentState(TypedDict, total=False):
    day: int
    obs: object
    decisions: list
    explanation: str
    executed: list
    day_profit: float
    daily_profit: list
    explanations: list
    profit: object


def build_agent(sim, policy, days=30, store=None, run_id=None, use_llm=False):
    tools = CampaignTools(sim)

    def analyze(state):                      # 1. read metrics via tool
        return {"obs": tools.get_metrics()}

    def decide(state):                       # 2. policy chooses actions
        return {"decisions": policy.decide_all(state["obs"])}

    def explain(state):                      # 3. human-readable summary (LLM optional)
        d = state["day"] + 1
        text = (llm.explain(d, state["decisions"], state["obs"]) if use_llm
                else llm.template_summary(d, state["decisions"], state["obs"]))
        return {"explanation": text, "explanations": state.get("explanations", []) + [text]}

    def execute(state):                      # 4. act through tool functions
        ids = state["obs"]["campaign_id"]
        return {"executed": [tools.execute(c, a) for c, (a, _) in zip(ids, state["decisions"])]}

    def evaluate(state):                     # 5. simulate the day, measure outcome
        profit = tools.next_day()
        return {"day": state["day"] + 1, "day_profit": float(profit.sum()), "profit": profit,
                "daily_profit": state["daily_profit"] + [float(profit.sum())]}

    def store_node(state):                   # 6. persist decision + outcome
        if store is not None:
            store.log_decisions(run_id, state["day"], state["obs"], state["decisions"], state["profit"])
        return {}

    g = StateGraph(AgentState)
    for name, fn in [("analyze", analyze), ("decide", decide), ("explain", explain),
                     ("execute", execute), ("evaluate", evaluate), ("store", store_node)]:
        g.add_node(name, fn)
    g.add_edge(START, "analyze")
    for a, b in [("analyze", "decide"), ("decide", "explain"), ("explain", "execute"),
                 ("execute", "evaluate"), ("evaluate", "store")]:
        g.add_edge(a, b)
    g.add_conditional_edges("store", lambda s: "analyze" if s["day"] < days else END)
    return g.compile()


def run_agent(policy, seed=0, days=30, store=None, use_llm=False) -> dict:
    sim = CampaignSimulator(seed=seed)
    run_id = store.start_run(policy.name, seed, days) if store else None
    graph = build_agent(sim, policy, days, store, run_id, use_llm)
    final = graph.invoke({"day": 0, "daily_profit": [], "explanations": []},
                         config={"recursion_limit": days * 8 + 10})
    h = sim.history[-days:]
    spend, revenue = float(sum(x["spend"].sum() for x in h)), float(sum(x["revenue"].sum() for x in h))
    res = dict(policy=policy.name, seed=seed, days=days, total_profit=float(sum(final["daily_profit"])),
               total_spend=spend, total_revenue=revenue, roas=revenue / spend if spend else 0.0,
               daily_profit=final["daily_profit"], explanations=final["explanations"], run_id=run_id,
               active_campaigns=int(sim.active.sum()))
    if store:
        store.finish_run(run_id, res)
    return res
