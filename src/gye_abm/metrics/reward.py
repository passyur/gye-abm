"""Per-household reward, kept by the model for every backend.

The RL backend trains on this reward, and every other backend is scored on it,
so "does RL beat the rules?" compares the same number. The ledger only adds up
money and harm that the model has already decided on. It draws no random
numbers and changes no state, so it cannot break the backend-swap guarantee.

Charges are made when they happen (mitigation when paid, premiums after the
yearly decisions, losses, harm and evacuation costs at the close of each event,
moving costs at year end). ``pending`` holds what each agent has accrued since
the RL environment last drained it; ``exits`` records agents that leave the
model (moved, turnover, end of a tourist's season).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from gye_abm.config import RewardConfig

COMPONENTS = ("structure", "harm", "mitigation", "evacuation", "premium", "move", "risk")


@dataclass(frozen=True, slots=True)
class Exit:
    agent_id: int
    agent_type: str
    reason: str  # move | turnover | season_end


class RewardLedger:
    def __init__(self, cfg: RewardConfig) -> None:
        self.cfg = cfg
        self.weights = {
            "structure": cfg.w_structure,
            "harm": cfg.w_harm,
            "mitigation": cfg.w_mitigation,
            "evacuation": cfg.w_evacuation,
            "premium": cfg.w_premium,
            "move": cfg.w_move,
            "risk": 1.0,
        }
        # per-agent accrual is only kept when someone drains it (the RL env)
        self.track_agents = False
        self.pending: dict[int, float] = defaultdict(float)
        self.exits: list[Exit] = []
        self.year_by_component: dict[str, float] = dict.fromkeys(COMPONENTS, 0.0)
        self.year_by_type: dict[str, float] = defaultdict(float)
        self.total = 0.0

    def charge(self, agent_id: int, agent_type: str, cost: float, component: str) -> float:
        """Record a cost (in $) for one agent; returns the (negative) reward."""
        if cost == 0.0:
            return 0.0
        r = -self.weights[component] * float(cost)
        if self.track_agents:
            self.pending[agent_id] += r
        self.year_by_component[component] += r
        self.year_by_type[agent_type] += r
        self.total += r
        return r

    def risk_penalty(self, event_loss: float, income: float) -> float:
        rho = self.cfg.risk_aversion
        if rho <= 0 or event_loss <= 0:
            return 0.0
        return rho * event_loss**2 / max(income, 1.0)

    def exit(self, agent_id: int, agent_type: str, reason: str) -> None:
        if self.track_agents:
            self.exits.append(Exit(agent_id, agent_type, reason))

    # ------------------------------------------------------------ consumers

    def drain(self) -> tuple[dict[int, float], list[Exit]]:
        """Rewards accrued and exits since the last drain (used by the RL env)."""
        pending, exits = dict(self.pending), list(self.exits)
        self.pending.clear()
        self.exits.clear()
        return pending, exits

    def close_year(self) -> dict[str, float]:
        """Columns for the yearly table; resets the per-year sums."""
        row = {"reward_total": sum(self.year_by_component.values())}
        row.update({f"reward_{c}": v for c, v in self.year_by_component.items()})
        for t in ("homeowner", "renter", "second_home", "tourist"):
            row[f"reward_{t}"] = self.year_by_type.get(t, 0.0)
        self.year_by_component = dict.fromkeys(COMPONENTS, 0.0)
        self.year_by_type = defaultdict(float)
        return row
