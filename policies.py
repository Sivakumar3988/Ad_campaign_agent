"""Single place to build any policy by name (used by API, agent and dashboard)."""
import json
from pathlib import Path

from rl import QPolicy
from rules import DoNothingPolicy, RulePolicy, Thresholds

MODELS = Path(__file__).with_name("models")
POLICY_NAMES = ["do_nothing", "rules_baseline", "rules_tuned", "q_learning"]


def get_policy(name: str):
    if name == "do_nothing":
        return DoNothingPolicy()
    if name == "rules_baseline":
        return RulePolicy(Thresholds(), "rules_baseline")
    if name == "rules_tuned":
        f = MODELS / "best_thresholds.json"
        if not f.exists():
            raise FileNotFoundError("Run `python train.py` first to create tuned thresholds.")
        d = json.loads(f.read_text())
        t = Thresholds(d["pause_roas"], d["decrease_roas"], d["increase_roas"], d["min_clicks"])
        return RulePolicy(t, "rules_tuned")
    if name == "q_learning":
        f = MODELS / "q_table.json"
        if not f.exists():
            raise FileNotFoundError("Run `python train.py` first to train the Q-table.")
        return QPolicy.load(f)
    raise ValueError(f"Unknown policy '{name}'. Choose from {POLICY_NAMES}")
