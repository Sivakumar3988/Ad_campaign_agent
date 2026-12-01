import numpy as np
import pandas as pd
import pytest

from agent import run_agent
from db import Store
from evaluate import run_episode
from metrics import add_metrics
from policies import get_policy
from rules import RulePolicy, Thresholds, decide
from simulator import MAX_BUDGET, MIN_BUDGET, CampaignSimulator


def test_metrics_and_zero_division():
    df = pd.DataFrame({"impressions": [1000, 0], "clicks": [50, 0], "conversions": [5, 0],
                       "spend": [100.0, 0.0], "revenue": [300.0, 0.0]})
    m = add_metrics(df)
    assert m.loc[0, "ctr"] == pytest.approx(0.05) and m.loc[0, "roas"] == pytest.approx(3.0)
    assert m.loc[0, "cpa"] == pytest.approx(20.0)
    assert (m.loc[1, ["ctr", "cvr", "cpa", "roas"]] == 0).all()


def test_simulator_is_deterministic():
    a, b = CampaignSimulator(seed=3).observe(), CampaignSimulator(seed=3).observe()
    pd.testing.assert_frame_equal(a, b)


def test_pause_stops_spend_and_budget_is_clipped():
    sim = CampaignSimulator(seed=1)
    sim.step(["PAUSE"] + ["KEEP"] * 19)
    assert sim.history[-1]["spend"][0] == 0 and not sim.active[0]
    for _ in range(60):
        sim.apply_action(1, "INCREASE_BUDGET")
    assert sim.budget[1] == MAX_BUDGET
    for _ in range(60):
        sim.apply_action(1, "DECREASE_BUDGET")
    assert sim.budget[1] == MIN_BUDGET


def test_rules():
    t = Thresholds()
    row = dict(active=True, clicks=500, roas=0.5)
    assert decide(row, t)[0] == "PAUSE"
    assert decide({**row, "roas": 1.0}, t)[0] == "DECREASE_BUDGET"
    assert decide({**row, "roas": 2.0}, t)[0] == "KEEP"
    assert decide({**row, "roas": 4.0}, t)[0] == "INCREASE_BUDGET"
    assert decide({**row, "clicks": 10}, t)[0] == "KEEP"          # too little data
    assert decide({**row, "active": False}, t)[0] == "KEEP"


def test_agent_graph_matches_plain_loop(tmp_path):
    p = RulePolicy()
    graph = run_agent(p, seed=5, days=10, store=Store(tmp_path / "t.db"))
    plain = run_episode(p, seed=5, days=10)
    assert graph["total_profit"] == pytest.approx(plain["total_profit"])
    assert len(graph["explanations"]) == 10


def test_store_roundtrip(tmp_path):
    s = Store(tmp_path / "t.db")
    run_agent(RulePolicy(), seed=2, days=5, store=s)
    rid = int(s.runs().iloc[0]["run_id"])
    assert len(s.decisions(rid)) == 5 * 20
    assert set(s.action_outcomes()["action"]) <= {"INCREASE_BUDGET", "DECREASE_BUDGET", "PAUSE", "KEEP"}


def test_optimised_policies_beat_doing_nothing():
    seeds = range(1000, 1005)
    nothing = np.mean([run_episode(get_policy("do_nothing"), s)["total_profit"] for s in seeds])
    for name in ("rules_baseline", "rules_tuned", "q_learning"):
        assert np.mean([run_episode(get_policy(name), s)["total_profit"] for s in seeds]) > nothing
