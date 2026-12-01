"""Tabular Q-learning for campaign actions (Step 6).

State  : (ROAS bucket, enough-data flag, budget-vs-initial bucket) -> 80 states
Action : INCREASE / DECREASE / PAUSE / KEEP
Reward : next-day profit of the campaign / its initial budget (scale-free)
PAUSE ends the campaign's episode (terminal): it earns 0 forever.

Design finding (see README): with gamma=0.9 the agent never learned to pause. Observed
ROAS is a NOISY view of a hidden truth (a partially observable problem), so a bad campaign
"might" bounce to a good-looking state and bootstrapped values get inflated. A short horizon
(gamma=0.3, close to a contextual bandit) fixed it. Training also keeps the checkpoint that
scores best on VALIDATION seeds, because RL on noisy rewards is high-variance.
"""
import json
from pathlib import Path

import numpy as np

from simulator import ACTIONS

ROAS_BINS = [0.5, 0.8, 1.2, 1.6, 2.0, 2.5, 3.5]
RATIO_BINS = [0.6, 0.9, 1.4, 2.2]
MIN_CLICKS = 200
VAL_SEEDS = list(range(2000, 2010))
MODELS = Path(__file__).with_name("models")


def state_of(roas: float, clicks: float, ratio: float) -> tuple[int, int, int]:
    return (int(np.digitize(roas, ROAS_BINS)), int(clicks >= MIN_CLICKS),
            int(np.digitize(ratio, RATIO_BINS)))


class QPolicy:
    name = "q_learning"

    def __init__(self, alpha=0.1, gamma=0.3, epsilon=0.0, seed=0):
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon
        self.Q: dict[tuple, np.ndarray] = {}
        self.rng = np.random.default_rng(seed)
        self.training = False

    def _q(self, s):
        return self.Q.setdefault(s, np.zeros(len(ACTIONS)))

    def decide_all(self, obs):
        out = []
        for r in obs.to_dict("records"):
            if not r["active"]:
                out.append(("KEEP", "Campaign is paused"))
                continue
            s = state_of(r["roas"], r["clicks"], r["budget_ratio"])
            q = self._q(s)
            if self.training and self.rng.random() < self.epsilon:
                a = int(self.rng.integers(len(ACTIONS)))
                out.append((ACTIONS[a], "explore"))
            else:
                a = ACTIONS.index("KEEP") if not q.any() else int(np.argmax(q))
                out.append((ACTIONS[a], f"Q-values {np.round(q, 2).tolist()} (state {s})"))
        return out

    def act(self, obs):
        return [a for a, _ in self.decide_all(obs)]

    def learn(self, obs, actions, profit, next_obs):
        if not self.training:
            return
        o, n = obs.to_dict("records"), next_obs.to_dict("records")
        for i, (r, r2) in enumerate(zip(o, n)):
            if not r["active"]:
                continue
            s = state_of(r["roas"], r["clicks"], r["budget_ratio"])
            a = ACTIONS.index(actions[i])
            reward = profit[i] / (r["budget"] / r["budget_ratio"])
            terminal = actions[i] == "PAUSE" or not r2["active"]
            future = 0.0 if terminal else self._q(
                state_of(r2["roas"], r2["clicks"], r2["budget_ratio"])).max()
            q = self._q(s)
            q[a] += self.alpha * (reward + self.gamma * future - q[a])

    # ---- persistence
    def save(self, path=MODELS / "q_table.json"):
        MODELS.mkdir(exist_ok=True)
        Path(path).write_text(json.dumps({",".join(map(str, k)): v.tolist() for k, v in self.Q.items()}))

    @classmethod
    def load(cls, path=MODELS / "q_table.json"):
        p = cls()
        data = json.loads(Path(path).read_text())
        p.Q = {tuple(int(x) for x in k.split(",")): np.array(v) for k, v in data.items()}
        return p


def _val_profit(p: QPolicy, days: int) -> float:
    from evaluate import run_episode
    was = (p.training, p.epsilon)
    p.training, p.epsilon = False, 0.0
    v = float(np.mean([run_episode(p, sd, days)["total_profit"] for sd in VAL_SEEDS]))
    p.training, p.epsilon = was
    return v


def train(episodes: int = 400, days: int = 30, start_seed: int = 10_000, eval_every: int = 25) -> QPolicy:
    from evaluate import run_episode
    p = QPolicy(seed=1)
    p.training = True
    best_val, best_Q = -np.inf, None
    for ep in range(episodes):
        p.epsilon = max(0.05, 0.4 * (1 - ep / (0.8 * episodes)))     # linear decay
        run_episode(p, start_seed + ep, days)
        if (ep + 1) % eval_every == 0:
            v = _val_profit(p, days)
            if v > best_val:
                best_val, best_Q = v, {k: q.copy() for k, q in p.Q.items()}
    p.Q, p.training, p.epsilon = best_Q, False, 0.0
    p.save()
    print(f"   best validation profit: {best_val:,.0f}")
    return p
