"""Tool functions the agent calls to act on the (simulated) ad platform."""
import numpy as np
import pandas as pd

from simulator import CampaignSimulator


class CampaignTools:
    def __init__(self, sim: CampaignSimulator):
        self.sim = sim

    def _idx(self, campaign_id: str) -> int:
        return self.sim.ids.index(campaign_id)

    def get_metrics(self) -> pd.DataFrame:
        return self.sim.observe()

    def _act(self, campaign_id: str, action: str) -> dict:
        i = self._idx(campaign_id)
        before = float(self.sim.budget[i])
        was_active = bool(self.sim.active[i])
        self.sim.apply_action(i, action)
        return dict(campaign_id=campaign_id, action=action, budget_before=before,
                    budget_after=float(self.sim.budget[i]), active=bool(self.sim.active[i]),
                    status="applied" if was_active else "skipped (paused)")

    def increase_budget(self, campaign_id: str) -> dict:
        return self._act(campaign_id, "INCREASE_BUDGET")

    def decrease_budget(self, campaign_id: str) -> dict:
        return self._act(campaign_id, "DECREASE_BUDGET")

    def pause_campaign(self, campaign_id: str) -> dict:
        return self._act(campaign_id, "PAUSE")

    def keep_campaign(self, campaign_id: str) -> dict:
        return self._act(campaign_id, "KEEP")

    def execute(self, campaign_id: str, action: str) -> dict:
        fn = {"INCREASE_BUDGET": self.increase_budget, "DECREASE_BUDGET": self.decrease_budget,
              "PAUSE": self.pause_campaign, "KEEP": self.keep_campaign}[action]
        return fn(campaign_id)

    def next_day(self) -> np.ndarray:
        return self.sim.advance_day()
