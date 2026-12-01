"""FastAPI service.   Run:  uvicorn api:app --reload      Docs: http://localhost:8000/docs"""
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from agent import run_agent
from db import Store
from policies import POLICY_NAMES, get_policy
from simulator import CampaignSimulator

app = FastAPI(title="Campaign Optimization Agent", version="1.0")
MODELS = Path(__file__).with_name("models")


class RecommendReq(BaseModel):
    seed: int = 0
    policy: str = "rules_tuned"


class SimulateReq(BaseModel):
    seed: int = 0
    days: int = Field(30, ge=1, le=90)
    policy: str = "rules_tuned"
    use_llm: bool = False


def _policy(name: str):
    try:
        return get_policy(name)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/health")
def health():
    return {"status": "ok", "policies": POLICY_NAMES}


@app.post("/recommend")
def recommend(req: RecommendReq):
    """Recommend an action for every campaign given today's metrics (no execution)."""
    obs = CampaignSimulator(seed=req.seed).observe()
    decisions = _policy(req.policy).decide_all(obs)
    rows = obs.round(3).to_dict("records")
    return {"policy": req.policy,
            "recommendations": [{"campaign_id": r["campaign_id"], "action": a, "reason": why,
                                 "roas": r["roas"], "cpa": r["cpa"], "ctr": r["ctr"], "cvr": r["cvr"],
                                 "budget": r["budget"]} for r, (a, why) in zip(rows, decisions)]}


@app.post("/simulate")
def simulate(req: SimulateReq):
    """Run the full LangGraph agent loop for N days and persist decisions + outcomes."""
    res = run_agent(_policy(req.policy), req.seed, req.days, Store(), req.use_llm)
    return {k: res[k] for k in ("run_id", "policy", "seed", "days", "total_profit", "total_spend",
                                "total_revenue", "roas", "active_campaigns", "daily_profit")}


@app.get("/runs")
def runs():
    return Store().runs().to_dict("records")


@app.get("/runs/{run_id}/decisions")
def run_decisions(run_id: int):
    df = Store().decisions(run_id)
    if df.empty:
        raise HTTPException(status_code=404, detail="run not found")
    return df.to_dict("records")


@app.get("/learning/action-outcomes")
def action_outcomes():
    """Average next-day profit per action across all stored history."""
    return Store().action_outcomes().to_dict("records")


@app.get("/benchmark")
def benchmark():
    f = MODELS / "benchmark.json"
    if not f.exists():
        raise HTTPException(status_code=404, detail="Run `python train.py` first")
    return json.loads(f.read_text())
