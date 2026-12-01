"""
Campaign simulator (Step 2).

Each campaign has HIDDEN true parameters (CPC, conversion rate, order value and a
'saturation' exponent). The agent only sees noisy aggregated metrics, exactly like a
real ad platform. Key realism: *diminishing returns* - scaling the budget raises CPC,
so ROAS falls as you spend more. This makes "increase budget" a real trade-off.

    effective_cpc = cpc * (budget / base_budget) ** saturation
"""
import numpy as np
import pandas as pd

from metrics import add_metrics

ACTIONS = ["INCREASE_BUDGET", "DECREASE_BUDGET", "PAUSE", "KEEP"]
BUDGET_STEP = 0.25
MIN_BUDGET, MAX_BUDGET = 20.0, 5000.0


class CampaignSimulator:
    def __init__(self, n: int = 20, seed: int = 0, window: int = 3):
        self.n, self.window = n, window
        self.reset(seed)

    # ------------------------------------------------------------------ setup
    def reset(self, seed: int | None = None) -> pd.DataFrame:
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        r, n = self.rng, self.n
        self.ids = [f"C{i:03d}" for i in range(n)]
        # hidden ground truth
        self.cpc = r.uniform(0.4, 2.5, n)
        self.cvr = r.uniform(0.005, 0.08, n)
        self.aov = r.uniform(20, 100, n)
        self.ctr = r.uniform(0.005, 0.05, n)
        self.sat = r.uniform(0.2, 0.6, n)
        # visible state
        self.initial_budget = r.choice([100, 250, 500, 1000], n).astype(float)
        self.base_budget = self.initial_budget.copy()
        self.budget = self.initial_budget.copy()
        self.active = np.ones(n, dtype=bool)
        self.day = 0
        self.history: list[dict] = []
        for _ in range(self.window):          # warm-up days so metrics exist
            self.advance_day()
        return self.observe()

    # --------------------------------------------------------------- dynamics
    def advance_day(self) -> np.ndarray:
        """Simulate one day. Returns per-campaign profit (revenue - spend)."""
        r, n = self.rng, self.n
        eff_cpc = self.cpc * (self.budget / self.base_budget) ** self.sat
        target = np.where(self.active, self.budget, 0.0) * r.uniform(0.85, 1.0, n)
        clicks = r.poisson(target / eff_cpc)
        conversions = r.binomial(clicks, self.cvr)
        impressions = np.round(clicks / self.ctr * r.uniform(0.95, 1.05, n))
        spend = clicks * eff_cpc
        revenue = conversions * self.aov * r.uniform(0.9, 1.1, n)
        self.day += 1
        self.history.append(dict(day=self.day, impressions=impressions, clicks=clicks,
                                 conversions=conversions, spend=spend, revenue=revenue))
        return revenue - spend

    def apply_action(self, i: int, action: str) -> None:
        """Apply ONE action to ONE campaign (used by the agent's tools)."""
        if not self.active[i]:
            return
        if action == "INCREASE_BUDGET":
            self.budget[i] = min(MAX_BUDGET, self.budget[i] * (1 + BUDGET_STEP))
        elif action == "DECREASE_BUDGET":
            self.budget[i] = max(MIN_BUDGET, self.budget[i] * (1 - BUDGET_STEP))
        elif action == "PAUSE":
            self.active[i] = False

    def step(self, actions: list[str]) -> np.ndarray:
        for i, a in enumerate(actions):
            self.apply_action(i, a)
        return self.advance_day()

    # ------------------------------------------------------------ observation
    def observe(self) -> pd.DataFrame:
        """Trailing-window metrics - all the agent is allowed to see."""
        recent = self.history[-self.window:]
        agg = {k: sum(h[k] for h in recent) for k in
               ("impressions", "clicks", "conversions", "spend", "revenue")}
        df = pd.DataFrame({"campaign_id": self.ids,
                           "budget": self.budget.copy(),
                           "budget_ratio": self.budget / self.initial_budget,
                           "active": self.active.copy(), **agg})
        return add_metrics(df)
