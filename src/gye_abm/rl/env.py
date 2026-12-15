"""PettingZoo parallel environment around :class:`GYEModel`.

The model is unchanged. It runs in a worker thread with a bridge backend: when
the model calls ``decide_batch`` the bridge hands the batch to the environment
and blocks until ``step`` brings the actions back. Only one side runs at a time,
so a seed gives the same run every time.

PettingZoo semantics used here:

* **Agents** are households, named ``{type}_{unique_id}``. Every live household
  is in ``env.agents`` at every step; one step is one decision point of the
  model (the yearly mitigation batch, the insurance batch, one tick of a fire
  event, the year-end tenure batch).
* **Who decides**: ``infos[agent]["deciding"]`` is True for the agents in the
  current batch. All others have only the no-op (``Action.NONE``) in their mask,
  and whatever they send is ignored.
* **Observations** are dicts: ``observation`` (the current RL feature vector)
  and ``action_mask`` (int8 over every ``Action``).
* **Rewards** at a step are what the model's :class:`RewardLedger` charged each
  agent since the previous step, so an agent's reward for a decision arrives
  over the steps until its next decision.
* **Termination and truncation**: a tourist terminates at the end of its
  season. A household that moves away (or leaves by exogenous turnover) is
  *truncated*, not terminated: its life goes on elsewhere, and treating the exit
  as the end of all costs would make moving look like escaping every future
  loss (and a new household takes the home, so for the area moving is a pure
  cost). At the end of the run the remaining households are truncated too. A
  truncated agent's last observation is the one it would see at next year's
  mitigation decision, for bootstrapping (``infos[agent]["bootstrap"]``).
* ``possible_agents`` grows as households are created (turnover and tourists
  are drawn during the run, and moves depend on decisions), so it holds every
  agent seen so far in the episode.
* ``infos[agent]["time"]`` is the decision time in years (year + season
  phase), for discounting by elapsed time.
"""

from __future__ import annotations

import functools
import queue
import threading
from typing import Any, ClassVar

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from gye_abm.agents.actions import Action, ActionMask, DecisionKind, build_mask
from gye_abm.agents.household import Household
from gye_abm.agents.observation import Observation
from gye_abm.backends.base import BaseBackend, Decision, RngArg
from gye_abm.config import Config
from gye_abm.render.rl_features import (
    ACTIONS,
    IDLE_ACTION,
    N_ACTIONS,
    N_FEATURES,
    idle_mask,
    mask_vector,
    rl_obs,
)

MINUTES_PER_YEAR = 365.0 * 24.0 * 60.0
# Exits that end an agent's time in the model but not its life: truncations.
TRUNCATING_EXITS = frozenset({"move", "turnover"})
_STOP = object()


class _Stop(BaseException):
    """Raised inside the model thread to unwind it when the env resets or closes."""


class _Bridge(BaseBackend):
    name = "rl_env"

    def __init__(self) -> None:
        self.to_env: queue.Queue[tuple[Any, ...]] = queue.Queue()
        self.from_env: queue.Queue[Any] = queue.Queue()

    def decide_batch(
        self, obs: list[Observation], masks: list[ActionMask], rng: RngArg
    ) -> list[Decision]:
        self.to_env.put(("decide", obs, masks))
        reply = self.from_env.get()
        if reply is _STOP:
            raise _Stop
        return [Decision(a, meta={"source": "rl_env"}) for a in reply]

    def decide(self, obs: Observation, mask: ActionMask, rng: np.random.Generator) -> Decision:
        return self.decide_batch([obs], [mask], rng)[0]


def agent_name(agent_type: str, agent_id: int) -> str:
    return f"{agent_type}_{agent_id}"


def decision_time(o: Observation, max_ticks: int) -> float:
    """Decision time in years: the yearly batches open the year, fire events sit
    mid-season (in event minutes), tenure closes it."""
    if o.kind is DecisionKind.MITIGATION:
        return float(o.year)
    if o.kind is DecisionKind.INSURANCE:
        return o.year + 0.001
    if o.kind is DecisionKind.TENURE:
        return o.year + 0.99
    minutes = ((o.event_index or 0) * max_ticks + (o.tick or 0)) * o.tick_minutes
    return o.year + 0.5 + minutes / MINUTES_PER_YEAR


class GYEParallelEnv(ParallelEnv):
    metadata: ClassVar[dict[str, Any]] = {
        "name": "gye_abm_v0",
        "render_modes": [],
        "is_parallelizable": True,
    }

    def __init__(self, cfg: Config, *, years: int | None = None) -> None:
        out = cfg.output.model_copy(update={"decision_log": "none", "agent_snapshots": False})
        update: dict[str, Any] = {"output": out}
        if years is not None:
            update["time"] = cfg.time.model_copy(update={"years": int(years)})
        self.cfg = cfg.model_copy(update=update)
        self._zero = np.zeros(N_FEATURES, np.float32)
        self._idle = idle_mask()
        self.possible_agents: list[str] = []
        self.agents: list[str] = []
        self.model: Any = None
        self._thread: threading.Thread | None = None
        self._bridge: _Bridge | None = None
        self._batch: list[str] = []
        self._batch_masks: list[ActionMask] = []
        self._batch_obs: list[Observation] = []
        self._by_name: dict[str, Household] = {}
        self._name_cache: dict[int, str] = {}
        self.unassigned_reward = 0.0
        self.done = True

    # ------------------------------------------------------------------ spaces

    @functools.cache  # noqa: B019 - one space object per agent, as PettingZoo asks
    def observation_space(self, agent: str) -> spaces.Space[Any]:
        return spaces.Dict(
            {
                "observation": spaces.Box(-5.0, 5.0, (N_FEATURES,), np.float32),
                "action_mask": spaces.Box(0, 1, (N_ACTIONS,), np.int8),
            }
        )

    @functools.cache  # noqa: B019
    def action_space(self, agent: str) -> spaces.Space[Any]:
        return spaces.Discrete(N_ACTIONS)

    # ------------------------------------------------------------------- loop

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        from gye_abm.model import GYEModel  # local: the model imports backends

        self.close()
        cfg = self.cfg if seed is None else self.cfg.model_copy(update={"seed": int(seed)})
        self._bridge = _Bridge()
        self.model = GYEModel(cfg, backend=self._bridge)
        self.model.reward.track_agents = True
        self.possible_agents, self.agents, self._by_name = [], [], {}
        self._name_cache = {}
        self.unassigned_reward = 0.0
        self.done = False
        self._thread = threading.Thread(
            target=self._run, args=(self.model, self._bridge), daemon=True
        )
        self._thread.start()
        obs, _, _, _, infos = self._sync()
        return obs, infos

    def step(
        self, actions: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, float], dict[str, bool], dict[str, bool], dict[str, Any]]:
        if self.done or self._bridge is None:
            raise RuntimeError("step() after the episode ended; call reset()")
        chosen = []
        for name, mask in zip(self._batch, self._batch_masks, strict=True):
            a = ACTIONS[int(actions[name])]
            if a not in mask:
                raise ValueError(f"{name} chose {a!r}, outside its mask {mask.allowed}")
            chosen.append(a)
        self._bridge.from_env.put(chosen)
        return self._sync()

    def close(self) -> None:
        if self._thread is not None and self._thread.is_alive() and self._bridge is not None:
            self._bridge.from_env.put(_STOP)
            self._thread.join(timeout=30)
        self._thread = None

    @staticmethod
    def _run(model: Any, bridge: _Bridge) -> None:
        try:
            model.run()
            bridge.to_env.put(("done",))
        except _Stop:
            return
        except BaseException as e:
            bridge.to_env.put(("error", e))

    # ----------------------------------------------------------------- handoff

    def _live(self) -> dict[str, Household]:
        m = self.model
        cache = self._name_cache
        out: dict[str, Household] = {}
        for s in sorted(m.residents):
            a = m.residents[s]
            uid = a.unique_id
            name = cache.get(uid)
            if name is None:
                name = cache[uid] = agent_name(a.agent_type, uid)
            out[name] = a
        for a in m.tourists:
            uid = a.unique_id
            name = cache.get(uid)
            if name is None:
                name = cache[uid] = agent_name(a.agent_type, uid)
            out[name] = a
        return out

    def _sync(
        self,
    ) -> tuple[dict[str, Any], dict[str, float], dict[str, bool], dict[str, bool], dict[str, Any]]:
        assert self._bridge is not None
        msg = self._bridge.to_env.get()
        if msg[0] == "error":
            self.done = True
            raise RuntimeError("the model failed inside the RL environment") from msg[1]
        pending, exits = self.model.reward.drain()
        exited = {agent_name(e.agent_type, e.agent_id): e.reason for e in exits}
        live = {n: a for n, a in self._live().items() if n not in exited}
        previous = set(self.agents)
        if msg[0] != "decide":
            # households created at the last year end never act: leave them out
            live = {n: a for n, a in live.items() if n in previous}
        gone = {n: exited.get(n, "removed") for n in previous if n not in live}
        for n in live:
            if n not in self._by_name:
                self.possible_agents.append(n)
            self._by_name[n] = live[n]

        obs: dict[str, Any] = {}
        infos: dict[str, Any] = {}
        terms: dict[str, bool] = {}
        truncs: dict[str, bool] = {}
        self._batch, self._batch_masks, self._batch_obs = [], [], []

        if msg[0] == "decide":
            batch_obs: list[Observation] = msg[1]
            masks: list[ActionMask] = msg[2]
            t = decision_time(batch_obs[0], self.cfg.event.max_ticks)
            kind = str(batch_obs[0].kind)
            deciding = {}
            for o, m in zip(batch_obs, masks, strict=True):
                n = agent_name(o.profile.agent_type, o.agent_id)
                deciding[n] = (o, m)
                self._batch.append(n)
                self._batch_masks.append(m)
                self._batch_obs.append(o)
            for n, a in live.items():
                if n in deciding:
                    o, m = deciding[n]
                    obs[n] = {"observation": rl_obs(o), "action_mask": mask_vector(m)}
                else:
                    obs[n] = {"observation": self._zero, "action_mask": self._idle}
                infos[n] = {
                    "deciding": n in deciding,
                    "agent_type": a.agent_type,
                    "kind": kind if n in deciding else None,
                    "time": t,
                }
                terms[n] = truncs[n] = False
            self.agents = list(live)
        else:  # the run is over: truncate everyone still here
            self.done = True
            t = float(self.model.year)
            for n, a in live.items():
                o, m = self._bootstrap_obs(a)
                obs[n] = {"observation": rl_obs(o), "action_mask": mask_vector(m)}
                infos[n] = {
                    "deciding": False,
                    "agent_type": a.agent_type,
                    "kind": None,
                    "time": t,
                    "bootstrap": True,
                }
                terms[n], truncs[n] = False, True
            self.agents = []

        for n, reason in gone.items():
            a = self._by_name[n]
            infos[n] = {
                "deciding": False,
                "agent_type": a.agent_type,
                "kind": None,
                "time": t,
                "exit_reason": reason,
            }
            if reason in TRUNCATING_EXITS:
                # the household's life goes on elsewhere: bootstrap, don't zero it
                o, m = self._bootstrap_obs(a)
                obs[n] = {"observation": rl_obs(o), "action_mask": mask_vector(m)}
                infos[n]["bootstrap"] = True
                terms[n], truncs[n] = False, True
            else:
                obs[n] = {"observation": self._zero, "action_mask": self._idle}
                terms[n], truncs[n] = True, False

        rewards = dict.fromkeys(obs, 0.0)
        name_of = {self._by_name[n].unique_id: n for n in rewards}
        for aid, r in pending.items():
            if aid in name_of:
                rewards[name_of[aid]] += r
            else:  # charged to an agent the env never saw (cannot happen today)
                self.unassigned_reward += r
        return obs, rewards, terms, truncs, infos

    def _bootstrap_obs(self, a: Household) -> tuple[Observation, ActionMask]:
        """What a household that stays would observe at next year's first decision."""
        m = self.model
        kind = DecisionKind.MITIGATION if a.agent_type != "tourist" else DecisionKind.EVENT
        ds, hard = m._ds(a)
        share = m._share(m._struct_adj, m.struct_ds >= 1)
        o = m._obs(a, kind, share_neighbors_mitigated=float(share[a.slot]))
        return o, build_mask(kind, a.mask_state(ds, hard))

    # ------------------------------------------------------------- shortcuts

    @property
    def deciding(self) -> list[str]:
        """Agents that decide at the current step, in batch order."""
        return list(self._batch)

    @property
    def batch(self) -> tuple[list[Observation], list[ActionMask]]:
        """The model's own observations and masks behind :attr:`deciding` (same order)."""
        return list(self._batch_obs), list(self._batch_masks)

    @staticmethod
    def noop() -> int:
        return IDLE_ACTION

    @staticmethod
    def action_of(index: int) -> Action:
        return ACTIONS[index]
