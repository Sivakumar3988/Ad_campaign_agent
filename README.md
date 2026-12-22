<<<<<<< HEAD
# AI Campaign Optimization Agent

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
=======
# Ad_campaign_agent

# 📈 Campaign Optimization Agent

An AI agent that analyses advertising-campaign performance, decides what to do with each campaign (**scale up, scale down, pause, or keep**), executes those actions through tool functions in a simulated ad platform, evaluates the profit outcome, stores every decision, and **improves itself** using hyper-parameter optimisation (Optuna) and reinforcement learning (Q-learning).

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![LangGraph](https://img.shields.io/badge/agent-LangGraph-green)
![FastAPI](https://img.shields.io/badge/api-FastAPI-009688)
![Streamlit](https://img.shields.io/badge/dashboard-Streamlit-ff4b4b)
![Optuna](https://img.shields.io/badge/HPO-Optuna-6f42c1)
![Tests](https://img.shields.io/badge/tests-11%20passing-brightgreen)

![Dashboard overview](screenshots/1_overview.png)

---

## ✨ Features

- **Metrics engine**: CTR, CVR, CPA and ROAS, safe against divide-by-zero.
- **Rule-based baseline**: transparent if-then policy where every decision carries a human-readable reason.
- **Realistic simulator**: hidden ground truth, noisy observations, and *diminishing returns* (scaling a budget makes clicks more expensive).
- **LangGraph agent**: `analyze → decide → explain → execute → evaluate → store`, looping day by day.
- **Tool functions**: `increase_budget`, `decrease_budget`, `pause_campaign`, `keep_campaign`.
- **SQLite memory**: every decision and its next-day profit outcome is stored.
- **Optuna tuning**: learns better decision thresholds, validated on held-out scenarios.
- **Q-learning**: tabular RL with validation-based checkpoint selection.
- **Optional LLM layer**: OpenAI writes plain-English daily summaries (falls back to a template offline).
- **FastAPI service** and **Streamlit dashboard**.
- **11 automated tests** (pytest).

---

## 🏗️ Architecture

```mermaid
flowchart LR
  SIM[Campaign Simulator] --> A[analyze<br/>metrics tool]
  A --> D[decide<br/>policy]
  D --> E[explain<br/>LLM or template]
  E --> X[execute<br/>tool functions]
  X --> V[evaluate<br/>simulate day + profit]
  V --> S[(SQLite<br/>decisions + outcomes)]
  S --> A
  S -.-> L[Optuna / Q-learning / Dashboard]
```

The policy is **pluggable**: `do_nothing`, `rules_baseline`, `rules_tuned` (Optuna) or `q_learning`. The LLM only *explains* decisions; it never makes them, so decisions stay measurable, cheap and deterministic.

---

## 🚀 Quick start

```bash
# 1. clone
git clone https://github.com/<your-username>/campaign-optimization-agent.git
cd campaign-optimization-agent

# 2. (recommended) virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. install
pip install -r requirements.txt

# 4. tune thresholds + train Q-learning + benchmark  (~2 minutes)
python train.py

# 5. launch
streamlit run dashboard.py     # dashboard -> http://localhost:8501
uvicorn api:app --reload       # API docs  -> http://localhost:8000/docs

# 6. test
pytest
```

> Pre-trained models are included in `models/`, so the dashboard also works without step 4.

**Optional LLM summaries:** set `OPENAI_API_KEY` (and optionally `OPENAI_MODEL`, default `gpt-4o-mini`). Without a key the project runs fully offline.

---

## 📊 Results

Evaluated on **20 held-out scenarios × 30 days** (never seen during tuning or training):

| Policy | Mean profit | vs hand-set rules |
|---|---|---|
| Do nothing | $258k | −55% |
| Rules (hand-set baseline) | $579k | baseline |
| Rules (Optuna-tuned) | $632k | **+9.1%** |
| Q-learning | $631k | **+9.0%** |

Tuned rules and Q-learning are statistically indistinguishable here (std across scenarios ≈ $285k).

---

## 🖥️ Dashboard

| Campaign decisions | Decision log |
|---|---|
| ![Campaigns](screenshots/2_campaigns.png) | ![Decision log](screenshots/3_decision_log.png) |

![Benchmark](screenshots/4_benchmark.png)

---

## 🔌 API

Start with `uvicorn api:app --reload`, then open **http://127.0.0.1:8000/docs**.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service status and available policies |
| POST | `/recommend` | Recommended action + reason for every campaign (no execution) |
| POST | `/simulate` | Run the full LangGraph agent for N days and store results |
| GET | `/runs` | List past runs |
| GET | `/runs/{run_id}/decisions` | Decisions and outcomes of one run |
| GET | `/learning/action-outcomes` | Average next-day profit per action from stored history |
| GET | `/benchmark` | Held-out benchmark results |

```bash
curl -X POST http://127.0.0.1:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"seed": 1, "policy": "rules_tuned"}'
```

---

## 🗂️ Project structure

```
campaign_agent/
├── simulator.py      # hidden-truth ad platform: noise + diminishing returns
├── metrics.py        # CTR, CVR, CPA, ROAS
├── rules.py          # baseline policy + do-nothing benchmark
├── optimize.py       # Optuna threshold tuning
├── rl.py             # Q-learning with validation checkpointing
├── policies.py       # policy registry
├── tools.py          # campaign action tool functions
├── agent.py          # LangGraph agent loop
├── llm.py            # optional OpenAI explanations
├── db.py             # SQLite store (runs, decisions, outcomes)
├── evaluate.py       # episode runner + benchmarking
├── train.py          # full pipeline: tune → train → benchmark
├── api.py            # FastAPI service
├── dashboard.py      # Streamlit dashboard
├── models/           # tuned thresholds, Q-table, benchmark results
├── screenshots/      # dashboard images
└── tests/            # pytest suite
```

---

## 🧠 Key findings

1. **Optuna moved the "scale up" threshold from ROAS 3.0 to about 1.9.** In the simulator, costs rise as budgets grow, so profit peaks where *marginal* ROAS = 1, which happens at a much lower average ROAS than the hand-set guess.
2. **Q-learning failed with a long horizon (γ = 0.9) and worked with γ = 0.3.** Observed ROAS is a noisy view of hidden truth (a partially observable problem), which inflated bootstrapped values so the agent never learned to pause bad campaigns. A short horizon, close to a contextual bandit, fixed it.
3. **RL is high-variance**, so training keeps the checkpoint with the best *validation* profit, and final numbers come from separate test seeds.
4. **The LangGraph agent and the plain loop produce identical profit** for the same policy and seed (covered by a test).

---

## ⚠️ Limitations

- The simulator is not real data. To go live, replace `CampaignSimulator` with a real Ads API client behind `tools.py`.
- The "average profit per action" chart is **descriptive, not causal** (good campaigns are the ones that get scaled). Use off-policy evaluation or randomised exploration before trusting logged data.
- Pausing is permanent (no resume action) and there is no shared account-level budget constraint.

## 🔭 Roadmap

- Thompson sampling / contextual bandits with uncertainty
- Function approximation (DQN or gradient-boosted Q)
- Multi-objective rewards (profit with a CPA cap)
- Guard-rails and human approval for large budget moves
- Connect to a real ads platform API

---

## 🛠️ Tech stack

Python · Pandas · NumPy · LangGraph · OpenAI API · Optuna · FastAPI · Streamlit · Plotly · SQLite · pytest


<img width="2160" height="2625" alt="1_overview" src="https://github.com/user-attachments/assets/38a8dfa5-f988-495c-ae1f-135409eb330b" />
<img width="2160" height="2625" alt="2_campaigns" src="https://github.com/user-attachments/assets/cc3c4d4c-d20e-4063-9b42-64b7f90e61c6" />
<img width="2160" height="2625" alt="3_decision_log" src="https://github.com/user-attachments/assets/291af0c0-2160-4349-b899-d92a30743002" />
<img width="2160" height="2625" alt="4_benchmark" src="https://github.com/user-attachments/assets/63a86535-f4e3-4750-a5c8-1d79fe01dc50" />





>>>>>>> 768af66e012a1beea2b03858cf4a32aa48fc5439
