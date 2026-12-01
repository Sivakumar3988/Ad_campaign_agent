"""Run the full pipeline: tune thresholds -> train Q-learning -> benchmark on held-out seeds."""
import json
import time

from evaluate import benchmark
from optimize import MODELS, TEST_SEEDS, tune
from policies import POLICY_NAMES, get_policy
from rl import train

if __name__ == "__main__":
    t0 = time.time()
    print("1/3 Optuna tuning ..."); best = tune(n_trials=60)
    print("   best thresholds:", best.to_dict())
    print("2/3 Q-learning ..."); train(episodes=400)
    print("3/3 Benchmark on held-out seeds", TEST_SEEDS[0], "-", TEST_SEEDS[-1])
    df = benchmark([get_policy(n) for n in POLICY_NAMES], TEST_SEEDS)
    MODELS.mkdir(exist_ok=True)
    (MODELS / "benchmark.json").write_text(df.to_json(orient="records", indent=2))
    print(df.round(1).to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")
