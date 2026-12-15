"""Behavioral backend: discrete-choice models fit to survey data (MNL primary, GBT check).

Predicts action probabilities and samples with the agent's generator (Gumbel-max,
which is an exact draw from the MNL probabilities); it never takes the argmax.

* **Mitigation**: MNL over ``{no_action} + available actions`` using the fitted
  utilities (no_action = 0).
* **Event**: at an agent's first decision in an event, and again whenever the
  situation escalates (higher warning or more vivid cue), a choice is drawn from
  the event MNL over the mask. If it is not an evacuation, a wait-and-see delay is
  drawn from the fitted log-normal; the agent keeps its waiting action (prepare,
  wait, defend, shelter) until the delay has elapsed, then leaves by the route
  drawn from the same MNL restricted to the evacuation alternatives. On
  escalation the deadline can only move earlier.
* **Insurance and tenure**: a binary logit each, if the survey asked (the tables are
  optional; both variants use the logit). Otherwise the rule backend decides (logged as
  ``meta.delegate``).

Every call draws a fixed number of random numbers, so an agent's stream never
depends on which branch it took.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from gye_abm.agents.actions import (
    ACTIONS_BY_KIND,
    EVACUATE_ACTIONS,
    Action,
    ActionMask,
    DecisionKind,
)
from gye_abm.agents.observation import Observation
from gye_abm.backends.base import BaseBackend, Decision, RngArg
from gye_abm.backends.behavioral_models import MNL, BehavioralModels
from gye_abm.render.features import (
    ALT_INDEX,
    EVENT_ALTS,
    MIT_FEATURES,
    RENDERER_VERSION,
    availability,
    blind_spots,
    cues_of,
    event_from_obs_batch,
    mitigation_from_obs,
)
from gye_abm.render.yearly import insurance_from_obs, moving_from_obs

_MIT_ACTIONS = ACTIONS_BY_KIND[DecisionKind.MITIGATION]
_CUE_LEVEL = {"none": 0, "smoke": 1, "flames": 2}
_STICKY = (Action.DEFEND, Action.SHELTER_IN_PLACE)
_EVAC_IDX = np.array([ALT_INDEX[a] for a in EVENT_ALTS if a in EVACUATE_ACTIONS])
DELAY_CLIP_MIN = (1.0, 720.0)  # same range as the survey's stated delays


@dataclass
class _EventState:
    level: tuple[int, int]  # (warning, cue) at the last (re)evaluation
    action: Action  # the waiting / committed action
    deadline: float  # minutes since event start at which the agent leaves


class BehavioralBackend(BaseBackend):
    name = "behavioral"

    def __init__(
        self,
        models: BehavioralModels,
        *,
        variant: str = "mnl",
        fallback: BaseBackend,
        reevaluate_on_escalation: bool = True,
        model_dir: str | None = None,
    ) -> None:
        if variant not in ("mnl", "gbt"):
            raise ValueError("variant must be mnl or gbt")
        if variant == "gbt" and models.gbt is None:
            raise ValueError("this model bundle has no GBT component")
        self.models = models
        self.variant = variant
        self.fallback = fallback
        self.reevaluate = reevaluate_on_escalation
        self.model_dir = model_dir
        self._state: dict[tuple[int, int, int | None], _EventState] = {}
        self._state_year: int | None = None
        self.name = f"behavioral_{variant}"
        # the model sees only what its survey asked about
        self._mit_cols = [MIT_FEATURES.index(f) for f in models.mit.features]

    @classmethod
    def from_dir(cls, directory: str | Path, **kw: Any) -> BehavioralBackend:
        models = BehavioralModels.load(Path(directory), need_gbt=kw.get("variant") == "gbt")
        return cls(models, model_dir=str(directory), **kw)

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "variant": self.variant,
            "model_dir": self.model_dir,
            "model_version": self.models.version,
            "renderer_version": self.models.meta.get("renderer_version", RENDERER_VERSION),
            "mitigation_cannot_respond_to": blind_spots(self.models.mit.features),
            "trained_on": {
                k: self.models.meta.get(k)
                for k in ("source", "truth_seed", "facts", "n_respondents", "split", "created")
            },
            "reevaluate_on_escalation": self.reevaluate,
            "yearly_fallback": self.fallback.info(),
            "fallback_decides": [
                str(k)
                for k, m in (
                    (DecisionKind.INSURANCE, self.models.insurance),
                    (DecisionKind.TENURE, self.models.moving),
                )
                if m is None
            ],
        }

    # ------------------------------------------------------------- utilities

    def _mit_utilities(self, X: np.ndarray) -> np.ndarray:
        X = X[:, self._mit_cols]
        if self.variant == "gbt":
            assert self.models.gbt is not None
            return self.models.gbt.mit_utilities(X)
        return self.models.mit.utilities(X)[:, 1]

    def _event_utilities(self, X: np.ndarray) -> np.ndarray:
        if self.variant == "gbt":
            assert self.models.gbt is not None
            return self.models.gbt.event_utilities(X)
        return self.models.event.utilities(X)

    def _delay(self, X: np.ndarray) -> tuple[np.ndarray, float]:
        if self.variant == "gbt":
            assert self.models.gbt is not None
            return self.models.gbt.delay_mean(X), self.models.gbt.delay_sigma
        return self.models.delay.mean(X), self.models.delay.sigma

    # ---------------------------------------------------------------- batch

    def decide(self, obs: Observation, mask: ActionMask, rng: np.random.Generator) -> Decision:
        return self.decide_batch([obs], [mask], [rng])[0]

    def decide_batch(
        self, obs: list[Observation], masks: list[ActionMask], rng: RngArg
    ) -> list[Decision]:
        if len(obs) != len(masks):
            raise ValueError("obs and masks must have equal length")
        rngs = [rng] * len(obs) if isinstance(rng, np.random.Generator) else list(rng)
        if len(rngs) != len(obs):
            raise ValueError("need one generator per observation")
        out: list[Decision | None] = [None] * len(obs)

        mit = [i for i, o in enumerate(obs) if o.kind is DecisionKind.MITIGATION]
        ev = [i for i, o in enumerate(obs) if o.kind is DecisionKind.EVENT]
        for i, o in enumerate(obs):
            if o.kind is DecisionKind.INSURANCE and self.models.insurance is not None:
                m = self.models.insurance
                x = insurance_from_obs(o, m.features)
                out[i] = self._yes_no(m, x, Action.INSURE, Action.NO_INSURE, masks[i], rngs[i])
            elif o.kind is DecisionKind.TENURE and self.models.moving is not None:
                m = self.models.moving
                x = moving_from_obs(o, m.features)
                out[i] = self._yes_no(m, x, Action.MOVE, Action.STAY, masks[i], rngs[i])
            elif o.kind in (DecisionKind.INSURANCE, DecisionKind.TENURE):
                d = self.fallback.decide(o, masks[i], rngs[i])
                out[i] = Decision(
                    d.action, d.probs, None, {**d.meta, "delegate": self.fallback.name}
                )

        if mit:
            cands: list[list[Action]] = [
                [a for a in masks[i].allowed if a is not Action.NO_ACTION] for i in mit
            ]
            blocks = [mitigation_from_obs(obs[i], c) for i, c in zip(mit, cands, strict=True)]
            stacked = np.concatenate(blocks) if any(len(c) for c in cands) else np.empty((0, 0))
            V = self._mit_utilities(stacked) if stacked.size else np.empty(0)
            pos = 0
            for i, c in zip(mit, cands, strict=True):
                v = V[pos : pos + len(c)]
                pos += len(c)
                out[i] = self._mitigation(masks[i], c, v, rngs[i])

        if ev:
            if self._state_year != obs[ev[0]].year:
                self._state.clear()
                self._state_year = obs[ev[0]].year
            # Pre-classify: waiting ticks that do not escalate or hit their deadline never read
            # event utilities or delay means, so skip feature building and model scoring for them.
            u_indices: list[int] = []
            u_pos: dict[int, int] = {}
            eval_u_pos: list[int] = []
            eval_pos: dict[int, int] = {}
            for i in ev:
                mask = masks[i]
                if mask.allowed == (Action.NONE,):
                    continue
                o = obs[i]
                key = (o.agent_id, o.year, o.event_index)
                level = (int(o.warning), 2 if o.flames_visible else 1 if o.smoke_visible else 0)
                st = self._state.get(key)
                escalated = st is not None and (level[0] > st.level[0] or level[1] > st.level[1])
                if st is None or (self.reevaluate and escalated):
                    pos = len(u_indices)
                    u_indices.append(i)
                    u_pos[i] = pos
                    eval_pos[i] = len(eval_u_pos)
                    eval_u_pos.append(pos)
                elif not (st.action in _STICKY and st.action in mask):
                    now = (o.tick or 0) * o.tick_minutes
                    if (
                        now >= st.deadline - 0.5 * o.tick_minutes
                        and availability(mask)[_EVAC_IDX].any()
                    ):
                        u_pos[i] = len(u_indices)
                        u_indices.append(i)
            U_sub = (
                self._event_utilities(X_u := event_from_obs_batch(obs, u_indices))
                if u_indices
                else None
            )
            if eval_u_pos:
                assert U_sub is not None
                mu_sub, sigma = self._delay(X_u[eval_u_pos])
            else:
                mu_sub, sigma = None, 0.0
            for i in ev:
                u = U_sub[u_pos[i]] if (U_sub is not None and i in u_pos) else None
                mu = float(mu_sub[eval_pos[i]]) if (mu_sub is not None and i in eval_pos) else 0.0
                out[i] = self._event(obs[i], masks[i], u, mu, sigma, rngs[i])
        assert all(d is not None for d in out)
        return out  # type: ignore[return-value]

    # ----------------------------------------------------- insurance and moving

    @staticmethod
    def _yes_no(
        m: MNL, x: np.ndarray, yes: Action, no: Action, mask: ActionMask, rng: np.random.Generator
    ) -> Decision:
        u = float(rng.random())
        if yes not in mask:  # no insurer will renew
            return Decision(no)
        p = float(1.0 / (1.0 + np.exp(-m.utilities(x)[0, 1])))
        return Decision(yes if u < p else no, probs={yes: p, no: 1.0 - p})

    # ------------------------------------------------------------ mitigation

    def _mitigation(
        self, mask: ActionMask, cands: list[Action], v: np.ndarray, rng: np.random.Generator
    ) -> Decision:
        g = rng.gumbel(size=len(_MIT_ACTIONS))
        acts = [Action.NO_ACTION, *cands]
        util = np.concatenate([[0.0], v])
        noise = np.array([g[_MIT_ACTIONS.index(a)] for a in acts])
        choice = acts[int(np.argmax(util + noise))]
        if Action.NO_ACTION not in mask:  # never happens with current masks; stay legal anyway
            choice = cands[int(np.argmax(v + noise[1:]))]
        p = np.exp(util - util.max())
        p /= p.sum()
        return Decision(choice, probs={a: float(x) for a, x in zip(acts, p, strict=True)})

    # ----------------------------------------------------------------- event

    def _event(
        self,
        o: Observation,
        mask: ActionMask,
        u: np.ndarray | None,
        mu: float,
        sigma: float,
        rng: np.random.Generator,
    ) -> Decision:
        g = rng.gumbel(size=len(EVENT_ALTS))
        z = float(rng.standard_normal())
        if mask.allowed == (Action.NONE,):
            return Decision(Action.NONE)
        tick = o.tick or 0
        now = tick * o.tick_minutes
        key = (o.agent_id, o.year, o.event_index)
        level = (int(o.warning), _CUE_LEVEL[cues_of(o)])
        st = self._state.get(key)
        escalated = st is not None and (level[0] > st.level[0] or level[1] > st.level[1])

        if st is None or (self.reevaluate and escalated):
            assert u is not None
            avail = availability(mask)
            V = np.where(avail, u, -np.inf)
            if not np.isfinite(V).any():  # GBT never saw any allowed class
                V = np.where(avail, 0.0, -np.inf)
            choice = EVENT_ALTS[int(np.argmax(V + g))]
            p = np.exp(V - V[np.isfinite(V)].max())
            probs = {a: float(x) for a, x in zip(EVENT_ALTS, p / p.sum(), strict=True) if a in mask}
            delay = float(np.clip(math.exp(mu + sigma * z), *DELAY_CLIP_MIN))
            deadline = now + delay
            if st is not None:
                deadline = min(deadline, st.deadline)
            meta = {"delay_min": round(delay, 1), "reevaluated": st is not None}
            self._state[key] = _EventState(
                (max(level[0], st.level[0]), max(level[1], st.level[1])) if st else level,
                choice,
                deadline,
            )
            return Decision(choice, probs=probs, meta=meta)

        if st.action in _STICKY and st.action in mask:
            return Decision(st.action)
        if now >= st.deadline - 0.5 * o.tick_minutes:  # leave at the nearest tick
            avail = availability(mask)
            ev_avail = avail[_EVAC_IDX]
            if ev_avail.any():
                assert u is not None
                V = np.where(ev_avail, u[_EVAC_IDX], -np.inf)
                if not np.isfinite(V).any():
                    V = np.where(ev_avail, 0.0, -np.inf)
                leave = EVENT_ALTS[int(_EVAC_IDX[int(np.argmax(V + g[_EVAC_IDX]))])]
                return Decision(leave, meta={"deadline_reached": True})
        wait = st.action if st.action in mask else Action.WAIT_AND_SEE
        if wait not in mask:
            wait = mask.allowed[0]
        return Decision(wait)
