"""Rollouts: play one episode of :class:`GYEParallelEnv` with fixed policies and
turn each household's decisions into PPO training samples.

Numpy only, so rollout workers never import torch.

Discounting is by elapsed time (a semi-Markov decision process): between two
decisions ``dt`` years apart the discount is ``gamma_year ** dt``. A decision
during a fire is minutes from the next, a yearly decision months from it. GAE's
lambda is applied per decision.

Each decision's reward is everything the model charged that household until its
next decision (or until it left). A tourist whose season ends finishes with value
0. Truncated households (moved, turnover, or still present when the run ends)
bootstrap from the critic's value of what they would see next year.

Human-regularised RL (``human`` given): the policy is the human anchor's
log-probabilities plus the network's adjustment, and departing from the anchor
costs ``kl_dollars`` per nat. A decision's own KL is the same whichever action is
drawn, so it enters the loss directly (:func:`gye_abm.rl.ppo.ppo_update`); what
the *next* decision will cost in KL is charged here, discounted, to the decision
that led there. The critic therefore values a state net of later penalties.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from gye_abm.agents.actions import ActionMask, DecisionKind
from gye_abm.agents.household import Household
from gye_abm.agents.observation import Observation
from gye_abm.backends.anchor import HumanAnchor, kl
from gye_abm.backends.base import BaseBackend, Decision, RngArg
from gye_abm.config import Config
from gye_abm.render.rl_features import (
    ACTIONS,
    N_ACTIONS,
    N_FEATURES,
    mask_vector,
    rl_obs,
    rl_obs_batch,
)
from gye_abm.rl.env import TRUNCATING_EXITS, decision_time
from gye_abm.rl.policy import TYPES, PolicySet

_CFG_CACHE_LIMIT = 32
_CFG_CACHE: dict[str, Config] = {}

SUMMARY_KEYS = (
    "reward_total",
    "reward_structure",
    "reward_harm",
    "reward_mitigation",
    "reward_evacuation",
    "reward_premium",
    "reward_move",
    "reward_risk",
    "reward_per_household_year",
    "harm_proxy",
    "structures_destroyed",
    "ds_share_final",
)


@dataclass
class _Step:
    x: np.ndarray
    m: np.ndarray
    a: int
    logp: float
    v: float
    t: float
    prior: np.ndarray
    kl: float = 0.0
    r: float = 0.0


@dataclass
class _Traj:
    agent_type: str
    steps: list[_Step] = field(default_factory=list)
    end_value: float = 0.0  # 0 if the agent left; critic bootstrap if truncated
    end_time: float | None = None


@dataclass
class Samples:
    """Training arrays for one agent type."""

    x: np.ndarray
    m: np.ndarray
    a: np.ndarray
    logp: np.ndarray
    adv: np.ndarray
    ret: np.ndarray
    prior: np.ndarray  # human log-probabilities; zeros for plain RL

    @classmethod
    def empty(cls, n_features: int) -> Samples:
        return cls(
            np.zeros((0, n_features), np.float32),
            np.zeros((0, N_ACTIONS), np.int8),
            np.zeros(0, np.int64),
            np.zeros(0, np.float32),
            np.zeros(0, np.float32),
            np.zeros(0, np.float32),
            np.zeros((0, N_ACTIONS), np.float32),
        )

    @staticmethod
    def concat(parts: list[Samples]) -> Samples:
        return Samples(*(np.concatenate([getattr(p, f) for p in parts]) for f in Samples.FIELDS))

    FIELDS = ("x", "m", "a", "logp", "adv", "ret", "prior")


def gae(
    rewards: np.ndarray,
    values: np.ndarray,
    times: np.ndarray,
    end_value: float,
    end_time: float | None,
    gamma_year: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Advantages and returns for one trajectory with time-based discounting."""
    k = len(rewards)
    adv = np.zeros(k, np.float64)
    nxt_t = np.append(times[1:], end_time if end_time is not None else times[-1])
    nxt_v = np.append(values[1:], end_value)
    disc = gamma_year ** np.maximum(nxt_t - times, 0.0)
    delta = rewards + disc * nxt_v - values
    acc = 0.0
    for i in range(k - 1, -1, -1):
        acc = delta[i] + (disc[i] * lam * acc if i < k - 1 else 0.0)
        adv[i] = acc
    return adv, adv + values


def run_episode(
    cfg: Config,
    policies: PolicySet,
    *,
    years: int,
    world_seed: int,
    sample_seed: int,
    gamma_year: float,
    lam: float,
    reward_scale: float,
    anchor: HumanAnchor | None = None,
    kl_dollars: float = 0.0,
) -> tuple[dict[str, Samples], dict[str, Any]]:
    from gye_abm.model import GYEModel

    out_cfg = cfg.output.model_copy(update={"decision_log": "none", "agent_snapshots": False})
    ecfg = cfg.model_copy(
        update={
            "output": out_cfg,
            "time": cfg.time.model_copy(update={"years": int(years)}),
            "seed": int(world_seed),
        }
    )
    rng = np.random.default_rng(sample_seed)
    trajs: dict[int, _Traj] = {}
    seen_agents: dict[int, Household] = {}
    live_prev: dict[int, Household] = {}
    dropped = 0.0
    unassigned = 0.0
    n_decisions = 0
    kl_total = 0.0
    max_ticks = ecfg.event.max_ticks

    def drain_and_credit(model: GYEModel, t_now: float, *, is_done: bool = False) -> None:
        nonlocal dropped, unassigned, live_prev
        pending, exits = model.reward.drain()
        exited = {e.agent_id: e.reason for e in exits}
        live: dict[int, Household] = {}
        for s in sorted(model.residents):
            a = model.residents[s]
            if a.unique_id not in exited:
                live[a.unique_id] = a
        for a in model.tourists:
            if a.unique_id not in exited:
                live[a.unique_id] = a
        if is_done:
            live = {aid: a for aid, a in live.items() if aid in live_prev}
        gone = {aid: exited.get(aid, "removed") for aid in live_prev if aid not in live}
        for aid, a in live.items():
            seen_agents[aid] = a

        # Compute neighbor mitigation share once per drain if any agent needs a bootstrap value.
        to_bootstrap: list[tuple[int, Household]] = []
        if is_done:
            for aid, a in live.items():
                if aid in trajs:
                    to_bootstrap.append((aid, a))
        for aid, reason in gone.items():
            if reason in TRUNCATING_EXITS and aid in trajs:
                to_bootstrap.append((aid, seen_agents[aid]))
        if to_bootstrap:
            mit_share = model._share(model._struct_adj, model.struct_ds >= 1)
            for aid, a in to_bootstrap:
                kind = DecisionKind.MITIGATION if a.agent_type != "tourist" else DecisionKind.EVENT
                o = model._obs(a, kind, share_neighbors_mitigated=float(mit_share[a.slot]))
                trajs[aid].end_value = float(policies[a.agent_type].value(rl_obs(o)[None])[0])
                trajs[aid].end_time = t_now

        for aid, r in pending.items():
            if aid not in live and aid not in gone:
                unassigned += r
            elif r != 0.0:
                open_tr = trajs.get(aid)
                if open_tr is None or not open_tr.steps:
                    dropped += r  # charged before the agent's first decision
                else:
                    open_tr.steps[-1].r += r / reward_scale
        live_prev = {} if is_done else live

    class _DirectRolloutBackend(BaseBackend):
        name = "rl_env"

        def decide(
            self, obs: Observation, mask: ActionMask, rng_arg: np.random.Generator
        ) -> Decision:
            return self.decide_batch([obs], [mask], [rng_arg])[0]

        def decide_batch(
            self, batch_obs: list[Observation], batch_masks: list[ActionMask], _rngs: RngArg
        ) -> list[Decision]:
            nonlocal n_decisions, kl_total
            t_now = decision_time(batch_obs[0], max_ticks)
            drain_and_credit(model, t_now, is_done=False)
            by_type: dict[str, list[int]] = defaultdict(list)
            for idx, o in enumerate(batch_obs):
                by_type[o.profile.agent_type].append(idx)
            priors = anchor.log_probs(batch_obs, batch_masks) if anchor is not None else None
            X_all = rl_obs_batch(batch_obs)
            M_all = np.asarray([mask_vector(m) for m in batch_masks], dtype=np.int8)
            chosen_idx = [0] * len(batch_obs)
            for t, idxs in by_type.items():
                X = X_all[idxs]
                M = M_all[idxs]
                G = rng.gumbel(size=(len(idxs), N_ACTIONS))
                if priors is None:
                    B = np.zeros((len(idxs), N_ACTIONS), np.float32)
                    a, lp, _ = policies.act(t, X, M, G)
                    K = np.zeros(len(idxs))
                else:
                    B = priors[idxs]
                    a, lp, logp = policies.act(t, X, M, G, B)
                    K = kl(logp, B, M)
                    kl_total += float(K.sum())
                v = policies[t].value(X)
                for j, i in enumerate(idxs):
                    aid = batch_obs[i].agent_id
                    tr = trajs.setdefault(aid, _Traj(t))
                    tr.steps.append(
                        _Step(
                            X[j],
                            M[j],
                            int(a[j]),
                            float(lp[j]),
                            float(v[j]),
                            t_now,
                            B[j],
                            float(K[j]),
                        )
                    )
                    chosen_idx[i] = int(a[j])
                n_decisions += len(idxs)
            acts = [ACTIONS[i] for i in chosen_idx]
            if anchor is not None:
                anchor.commit(batch_obs, acts)
            return [Decision(act, meta={"source": "rl_env"}) for act in acts]

    model = GYEModel(ecfg, backend=_DirectRolloutBackend())
    model.reward.track_agents = True
    model.run()
    drain_and_credit(model, float(model.year), is_done=True)

    parts: dict[str, list[Samples]] = defaultdict(list)
    for tr in trajs.values():
        s = tr.steps
        rew = np.array([x.r for x in s])
        val = np.array([x.v for x in s])
        tim = np.array([x.t for x in s])
        if kl_dollars > 0 and len(s) > 1:
            later = gamma_year ** np.diff(tim) * np.array([x.kl for x in s[1:]])
            rew[:-1] -= kl_dollars / reward_scale * later
        adv, ret = gae(rew, val, tim, tr.end_value, tr.end_time, gamma_year, lam)
        parts[tr.agent_type].append(
            Samples(
                np.stack([x.x for x in s]),
                np.stack([x.m for x in s]),
                np.array([x.a for x in s], np.int64),
                np.array([x.logp for x in s], np.float32),
                adv.astype(np.float32),
                ret.astype(np.float32),
                np.stack([x.prior for x in s]),
            )
        )
    out = {t: Samples.concat(parts[t]) if parts[t] else Samples.empty(N_FEATURES) for t in TYPES}
    summary = model.recorder.summary()
    stats: dict[str, Any] = {k: summary.get(k) for k in SUMMARY_KEYS}
    stats.update(
        world_seed=world_seed,
        decisions=n_decisions,
        dropped_reward=dropped,
        unassigned_reward=unassigned,
        human_kl=kl_total / max(n_decisions, 1),
    )
    return out, stats


def rollout_worker(job: dict[str, Any]) -> tuple[dict[str, Samples], dict[str, Any]]:
    """Process-pool entry point: rebuild config and policy, play one episode."""
    cfg_key = job.get("cfg_key")
    if cfg_key is None:
        cfg_key = json.dumps(job["cfg"], sort_keys=True)
    cfg = _CFG_CACHE.get(cfg_key)
    if cfg is None:
        cfg = Config.model_validate(job["cfg"])
        if len(_CFG_CACHE) >= _CFG_CACHE_LIMIT:
            _CFG_CACHE.clear()
        _CFG_CACHE[cfg_key] = cfg
    pols = PolicySet.from_arrays(job["arrays"], tuple(job["hidden"]), {})
    h = job.get("human")
    anchor = (
        HumanAnchor.from_config(cfg, h["anchor_dir"], variant=h["variant"], lapse=h["lapse"])
        if h
        else None
    )
    return run_episode(
        cfg,
        pols,
        years=job["years"],
        world_seed=job["world_seed"],
        sample_seed=job["sample_seed"],
        gamma_year=job["gamma_year"],
        lam=job["lam"],
        reward_scale=job["reward_scale"],
        anchor=anchor,
        kl_dollars=h["kl_dollars"] if h else 0.0,
    )
