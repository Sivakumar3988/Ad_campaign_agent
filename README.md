# Campaign Optimization Agent

An AI agent that analyses ad-campaign performance, decides what to do (scale, trim, pause, keep),
executes those actions through tool functions in a simulated ad platform, evaluates the profit
outcome, stores every decision, and improves its policy with hyper-parameter optimisation and
reinforcement learning.

```bash
pip install -r requirements.txt
python train.py                 # Optuna tuning + Q-learning + benchmark   (~2 min)
streamlit run dashboard.py      # dashboard   -> http://localhost:8501
uvicorn api:app --reload        # REST API    -> http://localhost:8000/docs
pytest                          # 11 tests
```
Optional: `export OPENAI_API_KEY=...` turns on LLM-written daily summaries (everything works offline without it).

## Architecture

```mermaid
flowchart LR
  SIM[Campaign Simulator] --> A[analyze: metrics tool]
  A --> D[decide: policy]
  D --> E[explain: LLM or template]
  E --> X[execute: tool functions]
  X --> V[evaluate: simulate day, measure profit]
  V --> S[(SQLite: decisions + outcomes)]
  S --> A
  S -.-> L[Optuna / Q-learning / dashboard]
```
The loop is a **LangGraph** state graph (`agent.py`). The policy is pluggable.

| File | Role |
|---|---|
| `simulator.py` | Hidden-truth ad platform with noise and diminishing returns |
| `metrics.py` | CTR, CVR, CPA, ROAS (divide-by-zero safe) |
| `rules.py` | Baseline threshold policy + do-nothing benchmark |
| `optimize.py` | Optuna tuning (train seeds) |
| `rl.py` | Tabular Q-learning with validation checkpointing |
| `tools.py` | `increase_budget`, `decrease_budget`, `pause_campaign`, `keep_campaign` |
| `agent.py` / `llm.py` | LangGraph orchestration / optional OpenAI explanations |
| `db.py` | SQLite runs + decisions + next-day outcomes |
| `api.py` / `dashboard.py` | FastAPI service / Streamlit UI |
| `evaluate.py`, `train.py`, `policies.py` | Episode runner, pipeline, policy registry |

## Results (20 held-out scenarios x 30 days, never seen during tuning/training)

| Policy | Mean profit | vs hand-set rules |
|---|---|---|
| Do nothing | $258k | -55% |
| Rules (hand-set) | $579k | baseline |
| Rules (Optuna-tuned) | $632k | **+9.1%** |
| Q-learning | $631k | **+9.0%** |

Tuned rules and Q-learning are statistically indistinguishable here (std across scenarios is ~$285k).

## Findings worth discussing

1. **Optuna moved `increase_roas` from 3.0 to ~1.9.** In the simulator, CPC rises with budget, so profit peaks
   where *marginal* ROAS = 1, i.e. average ROAS = 1/(1 - saturation) = 1.25-2.5. The hand-set 3.0 was too timid.
2. **Q-learning failed at gamma = 0.9 and worked at 0.3.** Observed ROAS is a noisy view of hidden truth
   (partial observability), so bootstrapped values were inflated and the agent never learned to PAUSE.
   A short horizon (close to a contextual bandit) fixed it.
3. **RL is high-variance**, so `rl.py` keeps the checkpoint with the best *validation* profit, and the final
   numbers come from separate test seeds.
4. **The LLM explains, it does not decide.** Numeric policies are measurable, cheap and deterministic.
5. **Tests prove the LangGraph agent and the plain loop give identical profit** for the same policy/seed.

## Limitations / next steps
- Simulator is not reality: replace `CampaignSimulator` with a real Ads API client behind the same `tools.py`.
- The "learning from history" chart is descriptive, not causal (selection bias): use off-policy evaluation
  or randomised exploration before trusting logged data.
- Pause is permanent (no resume action) and there is no shared account-level budget constraint.
- Natural upgrades: Thompson sampling, function approximation (DQN / gradient-boosted Q), multi-objective
  rewards (profit + CPA cap), guard-rails / human approval for large budget moves.
