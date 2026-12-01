"""Hyper-parameter optimisation of rule thresholds with Optuna (Step 4).

We tune on TRAIN seeds and report on held-out TEST seeds, so the improvement we show
is not just overfitting to the simulations the optimiser saw.
"""
import json
from pathlib import Path

import optuna

from evaluate import run_episode
from rules import RulePolicy, Thresholds

MODELS = Path(__file__).with_name("models")
TRAIN_SEEDS = list(range(0, 10))
TEST_SEEDS = list(range(1000, 1020))


def build_thresholds(trial: optuna.Trial) -> Thresholds:
    # Parametrise as gaps so that pause < decrease < increase always holds.
    pause = trial.suggest_float("pause_roas", 0.3, 1.3)
    decrease = pause + trial.suggest_float("gap_decrease", 0.05, 1.5)
    increase = decrease + trial.suggest_float("gap_increase", 0.05, 3.5)
    return Thresholds(pause, decrease, increase, trial.suggest_int("min_clicks", 50, 800, step=50))


def objective(trial: optuna.Trial, days: int = 30) -> float:
    policy = RulePolicy(build_thresholds(trial))
    profits = [run_episode(policy, s, days)["total_profit"] for s in TRAIN_SEEDS]
    return sum(profits) / len(profits)


def tune(n_trials: int = 60, days: int = 30) -> Thresholds:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(lambda t: objective(t, days), n_trials=n_trials)
    best = build_thresholds(optuna.trial.FixedTrial(study.best_params))
    MODELS.mkdir(exist_ok=True)
    (MODELS / "best_thresholds.json").write_text(json.dumps(
        {**best.to_dict(), "train_profit": study.best_value, "n_trials": n_trials}, indent=2))
    return best
