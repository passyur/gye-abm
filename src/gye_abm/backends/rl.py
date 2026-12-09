"""RL backend (M7): a trained PPO policy, one network per agent type.

RL is a normative benchmark. It learns what is optimal under the reward
(``Config.reward``), not what people do; report it as a reference for decision
quality (RQ2), never as a model of behavior.

Acting needs only numpy (see :mod:`gye_abm.rl.policy`). Every decision draws
exactly one Gumbel vector over all actions from the agent's RNG, whether or not
it is used, so the number of draws never depends on the policy.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from gye_abm.agents.actions import ActionMask
from gye_abm.agents.observation import Observation
from gye_abm.backends.base import BaseBackend, Decision, RngArg
from gye_abm.render.rl_features import ACTIONS, N_ACTIONS, mask_vector, rl_obs
from gye_abm.rl.policy import FRAMING, PolicySet


class RLBackend(BaseBackend):
    name = "rl"

    def __init__(
        self, policies: PolicySet, *, deterministic: bool = False, model_dir: str | None = None
    ) -> None:
        self.policies = policies
        self.deterministic = deterministic
        self.model_dir = model_dir
        self.name = "rl_greedy" if deterministic else "rl"

    @classmethod
    def from_dir(cls, path: str | Path, *, deterministic: bool = False) -> RLBackend:
        return cls(PolicySet.load(path), deterministic=deterministic, model_dir=str(path))

    def decide(self, obs: Observation, mask: ActionMask, rng: np.random.Generator) -> Decision:
        return self.decide_batch([obs], [mask], [rng])[0]

    def decide_batch(
        self, obs: list[Observation], masks: list[ActionMask], rng: RngArg
    ) -> list[Decision]:
        n = len(obs)
        if n != len(masks):
            raise ValueError("obs and masks must have equal length")
        if n == 0:
            return []
        rngs = [rng] * n if isinstance(rng, np.random.Generator) else list(rng)
        if len(rngs) != n:
            raise ValueError("need one generator per observation")
        X = np.stack([rl_obs(o) for o in obs])
        M = np.stack([mask_vector(m) for m in masks])
        G = np.stack([g.gumbel(size=N_ACTIONS) for g in rngs])  # fixed draws per decision
        groups: dict[str, list[int]] = defaultdict(list)
        for i, o in enumerate(obs):
            groups[o.profile.agent_type].append(i)
        out: list[Decision | None] = [None] * n
        for t, idx in groups.items():
            a, _, logp = self.policies.act(
                t, X[idx], M[idx], None if self.deterministic else G[idx]
            )
            for j, i in enumerate(idx):
                allowed = np.flatnonzero(M[i])
                out[i] = Decision(
                    ACTIONS[int(a[j])],
                    probs={ACTIONS[k]: float(np.exp(logp[j, k])) for k in allowed},
                    meta={"source": "rl", "policy": t},
                )
        return [d for d in out if d is not None]

    def info(self) -> dict[str, Any]:
        m = self.policies.meta
        return {
            "name": self.name,
            "framing": FRAMING,
            "model_dir": self.model_dir,
            "deterministic": self.deterministic,
            "policy_sha256": m.get("policy_sha256"),
            "renderer_version": m.get("renderer_version"),
            "renderer_fingerprint": m.get("renderer_fingerprint"),
            "train_seed": m.get("train_seed"),
            "iterations": m.get("iterations_done"),
        }
