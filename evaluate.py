"""Run a policy against the simulator and measure profit (Step 3)."""
import numpy as np
import pandas as pd

from simulator import CampaignSimulator


def run_episode(policy, seed: int, days: int = 30, n: int = 20, store=None, run_id=None) -> dict:
    sim = CampaignSimulator(n=n, seed=seed)
    obs = sim.observe()
    daily = []
    for d in range(1, days + 1):
        decisions = policy.decide_all(obs)
        actions = [a for a, _ in decisions]
        profit = sim.step(actions)
        next_obs = sim.observe()
        if hasattr(policy, "learn"):
            policy.learn(obs, actions, profit, next_obs)
        if store is not None:
            store.log_decisions(run_id, d, obs, decisions, profit)
        daily.append(float(profit.sum()))
        obs = next_obs
    h = sim.history[-days:]
    spend = float(sum(x["spend"].sum() for x in h))
    revenue = float(sum(x["revenue"].sum() for x in h))
    return dict(policy=policy.name, seed=seed, days=days,
                total_profit=float(sum(daily)), total_spend=spend, total_revenue=revenue,
                roas=revenue / spend if spend else 0.0, daily_profit=daily,
                active_campaigns=int(sim.active.sum()))


def benchmark(policies: list, seeds, days: int = 30) -> pd.DataFrame:
    rows = []
    for p in policies:
        res = [run_episode(p, s, days) for s in seeds]
        rows.append(dict(policy=p.name,
                         mean_profit=np.mean([r["total_profit"] for r in res]),
                         std_profit=np.std([r["total_profit"] for r in res]),
                         mean_roas=np.mean([r["roas"] for r in res]),
                         mean_spend=np.mean([r["total_spend"] for r in res])))
    return pd.DataFrame(rows)
