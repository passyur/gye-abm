"""The one seam between the simulation and the decision makers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from gye_abm.agents.actions import Action, ActionMask
from gye_abm.agents.observation import Observation

RngArg = np.random.Generator | Sequence[np.random.Generator]


@dataclass(frozen=True, slots=True)
class Decision:
    action: Action  # must satisfy the mask
    probs: dict[Action, float] | None = None  # if the backend can give them
    rationale: str | None = None  # LLM only; logged, never used by the sim
    meta: dict[str, Any] = field(default_factory=dict)  # latency, tokens, cache hit, model id


@runtime_checkable
class DecisionBackend(Protocol):
    name: str

    def decide(self, obs: Observation, mask: ActionMask, rng: np.random.Generator) -> Decision: ...

    def decide_batch(
        self, obs: list[Observation], masks: list[ActionMask], rng: RngArg
    ) -> list[Decision]: ...

    def info(self) -> dict[str, Any]: ...


class BaseBackend:
    """Default ``decide_batch``: loop over ``decide``.

    ``rng`` may be one generator (shared, used in order) or one generator per
    observation. The model passes one per agent, so an agent's draws never depend
    on which other agents decided in the same batch.
    """

    name = "base"

    def decide(self, obs: Observation, mask: ActionMask, rng: np.random.Generator) -> Decision:
        raise NotImplementedError

    def decide_batch(
        self, obs: list[Observation], masks: list[ActionMask], rng: RngArg
    ) -> list[Decision]:
        if len(obs) != len(masks):
            raise ValueError("obs and masks must have equal length")
        if isinstance(rng, np.random.Generator):
            return [self.decide(o, m, rng) for o, m in zip(obs, masks, strict=True)]
        if len(rng) != len(obs):
            raise ValueError("need one generator per observation")
        return [self.decide(o, m, g) for o, m, g in zip(obs, masks, rng, strict=True)]

    def info(self) -> dict[str, Any]:
        return {"name": self.name}

    def stats(self) -> dict[str, Any]:
        """Run-level counters (calls, cache hits, fallbacks); empty for most backends."""
        return {}

    def close(self) -> None:
        """Release resources (e.g. the LLM cache connection)."""
        return None


class InvalidDecisionError(RuntimeError):
    pass


def check_decision(d: Decision, mask: ActionMask, backend: str) -> Decision:
    if d.action not in mask:
        raise InvalidDecisionError(
            f"backend {backend!r} chose {d.action!r}, outside mask {mask.allowed}"
        )
    return d
