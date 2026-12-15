"""RL backend (M7): a trained PPO policy, one network per agent type.

RL is a normative benchmark. It learns what is optimal under the reward
(``Config.reward``), not what people do; report it as a reference for decision
quality (RQ2), never as a model of behavior.

Acting needs only numpy (see :mod:`gye_abm.rl.policy`). Every decision draws
exactly one Gumbel vector over all actions from the agent's RNG, whether or not
it is used, so the number of draws never depends on the policy.
"""

from __future__ import annotations

import functools
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from gye_abm.agents.actions import Action, ActionMask
from gye_abm.agents.observation import Observation
from gye_abm.backends.anchor import HumanAnchor
from gye_abm.backends.base import BaseBackend, Decision, RngArg
from gye_abm.config import Config, RLHumanConfig
from gye_abm.render.rl_features import (
    ACTION_INDEX,
    ACTIONS,
    N_ACTIONS,
    RL_RENDERER_VERSION,
    mask_vector,
    rl_obs_batch,
)
from gye_abm.rl.policy import FRAMING, HUMAN_FRAMING, PolicySet


@functools.lru_cache(maxsize=256)
def _allowed_pairs(mask: ActionMask) -> tuple[tuple[int, Action], ...]:
    return tuple((ACTION_INDEX[a], a) for a in mask.allowed)


class RLBackend(BaseBackend):
    name = "rl"

    def __init__(
        self, policies: PolicySet, *, deterministic: bool = False, model_dir: str | None = None
    ) -> None:
        self.policies = policies
        self.deterministic = deterministic
        self.model_dir = model_dir
        # a policy always sees the encoding it was trained on
        self.renderer_version = policies.meta.get("renderer_version", RL_RENDERER_VERSION)
        self.name = "rl_greedy" if deterministic else "rl"

    @classmethod
    def from_dir(cls, path: str | Path, *, deterministic: bool = False) -> RLBackend:
        pols = PolicySet.load(path)
        if pols.meta.get("human"):
            raise ValueError(
                f"{path} is a human-regularised policy: its network only adjusts the behavioral "
                "model. Run it with backend.name=rl_human and backend.rl_human.model_dir."
            )
        return cls(pols, deterministic=deterministic, model_dir=str(path))

    def _prior(self, obs: list[Observation], masks: list[ActionMask]) -> np.ndarray | None:
        """Log-probabilities the network adjusts (none for plain RL)."""
        return None

    def _commit(self, obs: list[Observation], actions: list[Action]) -> None:
        return None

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
        X = rl_obs_batch(obs, self.renderer_version)
        M = np.asarray([mask_vector(m) for m in masks], dtype=np.int8)
        G = np.stack([g.gumbel(size=N_ACTIONS) for g in rngs])  # fixed draws per decision
        B = self._prior(obs, masks)
        groups: dict[str, list[int]] = defaultdict(list)
        for i, o in enumerate(obs):
            groups[o.profile.agent_type].append(i)
        out: list[Decision | None] = [None] * n
        for t, idx in groups.items():
            a, _, logp = self.policies.act(
                t,
                X[idx],
                M[idx],
                None if self.deterministic else G[idx],
                None if B is None else B[idx],
            )
            probs_mat = np.exp(logp)
            meta = {"source": self.name, "policy": t}
            for j, i in enumerate(idx):
                row_p = probs_mat[j]
                out[i] = Decision(
                    ACTIONS[int(a[j])],
                    probs={act: float(row_p[k]) for k, act in _allowed_pairs(masks[i])},
                    meta=dict(meta),
                )
        done = [d for d in out if d is not None]
        self._commit(obs, [d.action for d in done])
        return done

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


class HumanRLBackend(RLBackend):
    """Human-regularised RL: the behavioral model's probabilities times a learned
    adjustment, trained to maximise reward minus a KL penalty for departing from
    the behavioral model (``train/train_rl.py`` with a ``human`` section).

    Not the normative benchmark (that is ``rl``), and only as descriptive as the
    survey the behavioral model was fitted to. Always sampled: taking the most
    likely action would turn a small chance of leaving per tick into never leaving.
    """

    name = "rl_human"

    def __init__(self, policies: PolicySet, anchor: HumanAnchor, *, model_dir: str | None) -> None:
        super().__init__(policies, model_dir=model_dir)
        self.anchor = anchor
        self.name = "rl_human"

    @classmethod
    def from_config(cls, cfg: Config, rh: RLHumanConfig) -> HumanRLBackend:
        pols = PolicySet.load(rh.model_dir)
        h = pols.meta.get("human")
        if not h:
            raise ValueError(f"{rh.model_dir} is a plain RL policy; run it with backend.name=rl")
        anchor = HumanAnchor.from_config(
            cfg, rh.anchor_dir or h["anchor_dir"], variant=h["variant"], lapse=h["lapse"]
        )
        if anchor.version != h["anchor_version"]:
            raise ValueError(
                f"{rh.model_dir} was trained against behavioral model {h['anchor_version']}, "
                f"but {rh.anchor_dir or h['anchor_dir']} holds {anchor.version}. "
                "Refit that model or retrain."
            )
        return cls(pols, anchor, model_dir=rh.model_dir)

    def _prior(self, obs: list[Observation], masks: list[ActionMask]) -> np.ndarray | None:
        return self.anchor.log_probs(obs, masks)

    def _commit(self, obs: list[Observation], actions: list[Action]) -> None:
        self.anchor.commit(obs, actions)

    def info(self) -> dict[str, Any]:
        return {
            **super().info(),
            "framing": HUMAN_FRAMING,
            "human": self.policies.meta.get("human"),
        }
