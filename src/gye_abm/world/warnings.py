"""Warnings: the local government's fixed trigger rule plus imperfect reach.

Zones are square blocks of ``zone_size`` cells. A zone's level rises to
READY / SET / GO when the fire front comes within the trigger distance of any
agent in it, and never falls within an event. Each agent has one uniform draw
per level per event; it receives level *l* iff the zone reached *l* and the draw
is below its reach. Draws are exogenous, so a policy that raises reach changes
who hears, holding the luck fixed.

Reach is therefore *per level*: where a zone goes through all three, a reach of 0.5
means 88% of people hear at least one. See :func:`per_level_reach`.
"""

from __future__ import annotations

import numpy as np

from gye_abm.agents.actions import WarningLevel
from gye_abm.config import PolicyConfig, WarningConfig


def effective_reach(cfg: WarningConfig, policy: PolicyConfig) -> dict[str, float]:
    reach = dict(cfg.reach)
    for t, add in policy.warnings.reach_add.items():
        reach[t] = reach.get(t, 0.0) + add
    if policy.tourist_alerts.tourist_reach is not None:
        reach["tourist"] = max(reach["tourist"], policy.tourist_alerts.tourist_reach)
    return {k: float(np.clip(v, 0.0, 1.0)) for k, v in reach.items()}


def per_level_reach(share: float, levels: int = 3) -> float:
    """The ``warnings.reach`` at which ``share`` of people get at least one warning, where
    ``levels`` of them were issued. Surveys ask about the share; the model draws per level."""
    return 1.0 - (1.0 - share) ** (1.0 / levels)


class WarningSystem:
    def __init__(
        self,
        cfg: WarningConfig,
        policy: PolicyConfig,
        locations: np.ndarray,  # (n, 2) agent cells
        agent_types: list[str],
        draws: np.ndarray,  # (n, 3) uniforms for READY, SET, GO
    ) -> None:
        m = policy.warnings.trigger_dist_mult
        self.thresholds = (cfg.ready_dist * m, cfg.set_dist * m, cfg.go_dist * m)
        reach = effective_reach(cfg, policy)
        self.reach = np.array([reach[t] for t in agent_types], float)
        zr = locations[:, 0] // cfg.zone_size
        zc = locations[:, 1] // cfg.zone_size
        _, self.zone = np.unique(zr * 10_000 + zc, return_inverse=True)
        self.n_zones = int(self.zone.max()) + 1 if len(self.zone) else 0
        self.zone_level = np.zeros(self.n_zones, np.int8)
        self.draws = draws
        self.agent_level = np.zeros(len(locations), np.int8)
        self.first_issued_tick: int | None = None

    def update(self, tick: int, agent_dist: np.ndarray) -> np.ndarray:
        """Advance zone levels from current fire distances; return per-agent known level."""
        if self.n_zones == 0:
            return self.agent_level
        zmin = np.full(self.n_zones, np.inf)
        np.minimum.at(zmin, self.zone, agent_dist)
        ready, set_, go = self.thresholds
        lvl = np.where(
            zmin <= go,
            WarningLevel.GO,
            np.where(
                zmin <= set_, WarningLevel.SET, np.where(zmin <= ready, WarningLevel.READY, 0)
            ),
        ).astype(np.int8)
        np.maximum(self.zone_level, lvl, out=self.zone_level)
        if self.first_issued_tick is None and (self.zone_level > 0).any():
            self.first_issued_tick = tick
        zl = self.zone_level[self.zone]
        for level in (1, 2, 3):
            got = (zl >= level) & (self.draws[:, level - 1] < self.reach)
            self.agent_level[got] = np.maximum(self.agent_level[got], level)
        return self.agent_level
