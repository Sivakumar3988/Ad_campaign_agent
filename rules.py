"""Baseline rule-based policy. Thresholds are tunable (Optuna, Step 4)."""
from dataclasses import dataclass, asdict


@dataclass
class Thresholds:
    pause_roas: float = 0.8      # below this -> losing money badly
    decrease_roas: float = 1.5   # below this -> underperforming
    increase_roas: float = 3.0   # above this -> scale up
    min_clicks: int = 200        # not enough data -> don't act

    def to_dict(self):
        return asdict(self)


def decide(row, t: Thresholds) -> tuple[str, str]:
    """Return (action, reason) for one campaign row."""
    if not row["active"]:
        return "KEEP", "Campaign is paused"
    if row["clicks"] < t.min_clicks:
        return "KEEP", f"Only {int(row['clicks'])} clicks; insufficient data"
    if row["roas"] < t.pause_roas:
        return "PAUSE", f"ROAS {row['roas']:.2f} < {t.pause_roas:.2f}"
    if row["roas"] < t.decrease_roas:
        return "DECREASE_BUDGET", f"ROAS {row['roas']:.2f} < {t.decrease_roas:.2f}"
    if row["roas"] >= t.increase_roas:
        return "INCREASE_BUDGET", f"ROAS {row['roas']:.2f} >= {t.increase_roas:.2f}"
    return "KEEP", f"ROAS {row['roas']:.2f} is acceptable"


class RulePolicy:
    def __init__(self, thresholds: Thresholds | None = None, name: str = "rules_baseline"):
        self.t, self.name = thresholds or Thresholds(), name

    def decide_all(self, obs):
        return [decide(r, self.t) for r in obs.to_dict("records")]

    def act(self, obs):
        return [a for a, _ in self.decide_all(obs)]


class DoNothingPolicy:
    name = "do_nothing"

    def decide_all(self, obs):
        return [("KEEP", "No-op benchmark")] * len(obs)

    def act(self, obs):
        return ["KEEP"] * len(obs)
