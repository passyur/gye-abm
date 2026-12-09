"""Trivial backends used by tests and as null references."""

from __future__ import annotations

from typing import Any

import numpy as np

from gye_abm.agents.actions import Action, ActionMask
from gye_abm.agents.observation import Observation
from gye_abm.backends.base import BaseBackend, Decision


class RandomBackend(BaseBackend):
    """Uniform over the mask. A floor for RQ2, and a mask-respecting fuzzer."""

    name = "random"

    def decide(self, obs: Observation, mask: ActionMask, rng: np.random.Generator) -> Decision:
        i = int(rng.integers(len(mask.allowed)))
        p = 1.0 / len(mask.allowed)
        return Decision(mask.allowed[i], probs=dict.fromkeys(mask.allowed, p))


class ReplayBackend(BaseBackend):
    """Replays decisions recorded from another run, keyed by (slot, kind, year, event, tick).

    Used by the backend-swap identity test: replaying backend A's decisions must
    reproduce A's run exactly, which shows nothing outside the decision seam
    depends on which backend is plugged in.
    """

    name = "replay"

    def __init__(self, table: dict[tuple[Any, ...], Action], fallback: BaseBackend) -> None:
        self.table = table
        self.fallback = fallback
        self.misses = 0

    @staticmethod
    def key(obs: Observation) -> tuple[Any, ...]:
        return (obs.slot, str(obs.kind), obs.year, obs.event_index, obs.tick)

    def decide(self, obs: Observation, mask: ActionMask, rng: np.random.Generator) -> Decision:
        a = self.table.get(self.key(obs))
        if a is None:
            self.misses += 1
            return self.fallback.decide(obs, mask, rng)
        return Decision(a)
