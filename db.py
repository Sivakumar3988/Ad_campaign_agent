"""SQLite store for runs, decisions and their outcomes (Step 3)."""
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DB_PATH = Path(os.getenv("CAMPAIGN_DB", Path(__file__).with_name("campaign_agent.db")))

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id INTEGER PRIMARY KEY AUTOINCREMENT,
  policy TEXT, seed INTEGER, days INTEGER, created_at TEXT,
  total_profit REAL, total_spend REAL, total_revenue REAL, roas REAL);
CREATE TABLE IF NOT EXISTS decisions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id INTEGER, day INTEGER, campaign_id TEXT, action TEXT, reason TEXT,
  roas REAL, cpa REAL, ctr REAL, cvr REAL, budget REAL, spend REAL, revenue REAL,
  outcome_profit REAL,           -- the profit earned the day AFTER the action
  FOREIGN KEY(run_id) REFERENCES runs(run_id));
CREATE INDEX IF NOT EXISTS idx_dec_run ON decisions(run_id);
"""


class Store:
    def __init__(self, path=None):
        path = path or DB_PATH
        self.path = str(path)
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self):
        return sqlite3.connect(self.path)

    def start_run(self, policy: str, seed: int, days: int) -> int:
        with self._conn() as c:
            cur = c.execute("INSERT INTO runs(policy,seed,days,created_at) VALUES(?,?,?,?)",
                            (policy, seed, days, datetime.now(timezone.utc).isoformat(timespec="seconds")))
            return cur.lastrowid

    def finish_run(self, run_id: int, res: dict) -> None:
        with self._conn() as c:
            c.execute("UPDATE runs SET total_profit=?,total_spend=?,total_revenue=?,roas=? WHERE run_id=?",
                      (res["total_profit"], res["total_spend"], res["total_revenue"], res["roas"], run_id))

    def log_decisions(self, run_id, day, obs: pd.DataFrame, decisions, profit) -> None:
        rows = [(run_id, day, r["campaign_id"], a, why, float(r["roas"]), float(r["cpa"]),
                 float(r["ctr"]), float(r["cvr"]), float(r["budget"]), float(r["spend"]),
                 float(r["revenue"]), float(p))
                for r, (a, why), p in zip(obs.to_dict("records"), decisions, profit)]
        with self._conn() as c:
            c.executemany("""INSERT INTO decisions(run_id,day,campaign_id,action,reason,roas,cpa,ctr,
                             cvr,budget,spend,revenue,outcome_profit)
                             VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""", rows)

    def runs(self) -> pd.DataFrame:
        with self._conn() as c:
            return pd.read_sql("SELECT * FROM runs ORDER BY run_id DESC", c)

    def decisions(self, run_id: int) -> pd.DataFrame:
        with self._conn() as c:
            return pd.read_sql("SELECT * FROM decisions WHERE run_id=? ORDER BY day,campaign_id",
                               c, params=(run_id,))

    def action_outcomes(self) -> pd.DataFrame:
        """Average next-day profit per action across ALL history - 'learning from outcomes'."""
        with self._conn() as c:
            return pd.read_sql("""SELECT action, COUNT(*) AS n, ROUND(AVG(outcome_profit),2) AS avg_profit
                                  FROM decisions GROUP BY action""", c)
