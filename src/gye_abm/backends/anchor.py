"""What a person would do here: the fitted behavioral model as per-decision
action probabilities, for human-regularised RL (``rl_human``).

:class:`BehavioralBackend` *samples* behavior and carries hidden state through a
fire (a drawn wait-and-see deadline). Regularising an RL policy toward it needs
probabilities instead, so this class integrates the hidden deadline out:

* **first decision in an event, and every escalation**: the event MNL over the mask;
* **while waiting**: the hazard that the (log-normal) deadline falls in this tick,
  given that the household is still here, times the MNL over evacuation routes;
  the rest of the probability stays on what the household is already doing;
* **defending or sheltering**: keep doing it until the next escalation;
* **mitigation**: the mitigation MNL, with no action as the outside option;
* **insurance and tenure**: the rule backend's closed-form probabilities. The
  survey has no data on these two, so here "what people do" is the rule baseline.

Sampling from these probabilities reproduces :class:`BehavioralBackend`'s
distribution exactly (apart from ``lapse``). The state follows what the household
*actually did* (:meth:`HumanAnchor.commit`), so after the learned policy deviates,
the anchor answers "what would a person in this position do next".

``lapse`` mixes in a little uniform probability over the mask. It keeps the KL
penalty finite where the behavioral model says "never".
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from gye_abm.agents.actions import Action, ActionMask, DecisionKind
from gye_abm.agents.observation import Observation
from gye_abm.backends.behavioral import (
    _EVAC_IDX,
    _STICKY,
    DELAY_CLIP_MIN,
    BehavioralBackend,
)
from gye_abm.backends.rules import RuleBackend
from gye_abm.config import Config
from gye_abm.render.features import (
    EVENT_ALTS,
    availability,
    event_from_obs_batch,
    mitigation_from_obs,
)
from gye_abm.render.rl_features import ACTION_INDEX, N_ACTIONS, mask_vector

_EVENT_TO_ACTION = np.array([ACTION_INDEX[a] for a in EVENT_ALTS])


@dataclass
class _Event:
    level: tuple[int, int]
    action: Action
    draws: list[tuple[float, float, float]] = field(default_factory=list)  # (start, mu, sigma)
    checked: float = -math.inf  # every deadline is known to be later than this


def _softmax(v: np.ndarray, avail: np.ndarray) -> np.ndarray:
    """Probabilities over the available entries (uniform if none has a finite utility)."""
    v = np.where(avail, v, -np.inf)
    if not np.isfinite(v).any():
        v = np.where(avail, 0.0, -np.inf)
    p = np.exp(v - v.max())
    return p / p.sum()


def _survival(draws: list[tuple[float, float, float]], at: float) -> float:
    """P(every drawn deadline is later than ``at``); delays are clipped log-normals."""
    s = 1.0
    for start, mu, sigma in draws:
        d = at - start
        if d < DELAY_CLIP_MIN[0]:
            continue
        if d >= DELAY_CLIP_MIN[1]:
            return 0.0
        s *= float(ndtr(-(math.log(d) - mu) / sigma))
    return s


class HumanAnchor:
    def __init__(self, behavioral: BehavioralBackend, rules: RuleBackend, *, lapse: float) -> None:
        if not 0.0 < lapse < 1.0:
            raise ValueError("lapse must be in (0, 1): the KL penalty needs full support")
        self.behavioral = behavioral
        self.rules = rules
        self.lapse = lapse
        self._state: dict[tuple[int, int, int | None], _Event] = {}
        self._year: int | None = None

    @classmethod
    def from_config(
        cls, cfg: Config, model_dir: str | Path, *, variant: str, lapse: float
    ) -> HumanAnchor:
        rules = RuleBackend(cfg.backend.rules, smoke_radius=cfg.event.smoke_radius)
        b = BehavioralBackend.from_dir(
            model_dir,
            variant=variant,
            fallback=rules,
            reevaluate_on_escalation=cfg.backend.behavioral.reevaluate_on_escalation,
        )
        return cls(b, rules, lapse=lapse)

    @property
    def version(self) -> str:
        return self.behavioral.models.version

    # ---------------------------------------------------------- probabilities

    def log_probs(self, obs: Sequence[Observation], masks: Sequence[ActionMask]) -> np.ndarray:
        """(n, N_ACTIONS) log-probabilities; 0 where the action is not allowed
        (those entries are masked by the policy and must stay finite)."""
        n = len(obs)
        P = np.zeros((n, N_ACTIONS))
        mit = [i for i, o in enumerate(obs) if o.kind is DecisionKind.MITIGATION]
        ev = [
            i
            for i, o in enumerate(obs)
            if o.kind is DecisionKind.EVENT and masks[i].allowed != (Action.NONE,)
        ]
        if mit:
            self._mitigation(obs, masks, mit, P)
        if ev:
            self._event(obs, masks, ev, P)
        for i, o in enumerate(obs):
            if o.kind is DecisionKind.INSURANCE:
                p = self._p_insure(o) if Action.INSURE in masks[i] else 0.0
                P[i, ACTION_INDEX[Action.INSURE]] = p
                P[i, ACTION_INDEX[Action.NO_INSURE]] = 1.0 - p
            elif o.kind is DecisionKind.TENURE:
                p = self._p_move(o)
                P[i, ACTION_INDEX[Action.MOVE]] = p
                P[i, ACTION_INDEX[Action.STAY]] = 1.0 - p
            elif masks[i].allowed == (Action.NONE,):
                P[i, ACTION_INDEX[Action.NONE]] = 1.0
        M = np.stack([mask_vector(m) for m in masks]).astype(bool)
        P = (1.0 - self.lapse) * P + self.lapse * M / M.sum(axis=1, keepdims=True)
        return np.log(np.where(M, P, 1.0)).astype(np.float32)

    def _mitigation(
        self,
        obs: Sequence[Observation],
        masks: Sequence[ActionMask],
        idx: list[int],
        P: np.ndarray,
    ) -> None:
        cands = [[a for a in masks[i].allowed if a is not Action.NO_ACTION] for i in idx]
        if any(cands):
            X = np.concatenate(
                [mitigation_from_obs(obs[i], c) for i, c in zip(idx, cands, strict=True)]
            )
            V = self.behavioral._mit_utilities(X)
        else:
            V = np.empty(0)
        pos = 0
        for i, c in zip(idx, cands, strict=True):
            v = np.concatenate([[0.0], V[pos : pos + len(c)]])
            pos += len(c)
            p = _softmax(v, np.ones(len(v), dtype=bool))
            for a, x in zip([Action.NO_ACTION, *c], p, strict=True):
                P[i, ACTION_INDEX[a]] = x

    def _event(
        self,
        obs: Sequence[Observation],
        masks: Sequence[ActionMask],
        idx: list[int],
        P: np.ndarray,
    ) -> None:
        if self._year != obs[idx[0]].year:
            self._state.clear()
            self._year = obs[idx[0]].year
        u_indices: list[int] = []
        u_pos: dict[int, int] = {}
        eval_u_pos: list[int] = []
        eval_pos: dict[int, int] = {}
        meta_by_i: dict[
            int, tuple[tuple[int, int], tuple[int, int, int | None], _Event | None, bool]
        ] = {}
        for i in idx:
            o, mask = obs[i], masks[i]
            level = (int(o.warning), 2 if o.flames_visible else 1 if o.smoke_visible else 0)
            key = (o.agent_id, o.year, o.event_index)
            st = self._state.get(key)
            escalated = st is not None and (level[0] > st.level[0] or level[1] > st.level[1])
            eval_now = st is None or (self.behavioral.reevaluate and escalated)
            meta_by_i[i] = (level, key, st, eval_now)
            if eval_now:
                pos = len(u_indices)
                u_indices.append(i)
                u_pos[i] = pos
                eval_pos[i] = len(eval_u_pos)
                eval_u_pos.append(pos)
            elif st is not None and not (st.action in _STICKY and st.action in mask):
                u_pos[i] = len(u_indices)
                u_indices.append(i)
        U_sub = (
            self.behavioral._event_utilities(X_u := event_from_obs_batch(obs, u_indices))
            if u_indices
            else None
        )
        if eval_u_pos:
            assert U_sub is not None
            mu_sub, sigma = self.behavioral._delay(X_u[eval_u_pos])
        else:
            mu_sub, sigma = None, 0.0
        for i in idx:
            o, mask = obs[i], masks[i]
            level, key, st, eval_now = meta_by_i[i]
            now = (o.tick or 0) * o.tick_minutes
            if eval_now:
                assert U_sub is not None and mu_sub is not None
                avail = availability(mask)
                P[i, _EVENT_TO_ACTION] = _softmax(U_sub[u_pos[i]], avail)
                if st is None:
                    st = self._state[key] = _Event(level, Action.WAIT_AND_SEE)
                else:
                    st.level = (max(level[0], st.level[0]), max(level[1], st.level[1]))
                st.draws.append((now, float(mu_sub[eval_pos[i]]), sigma))
                continue
            assert st is not None
            if st.action in _STICKY and st.action in mask:
                P[i, ACTION_INDEX[st.action]] = 1.0
                continue
            # leaves at this tick if the deadline is within half a tick of now
            upto = now + 0.5 * o.tick_minutes
            before = _survival(st.draws, st.checked)
            stay = _survival(st.draws, upto) / before if before > 1e-12 else 0.0
            st.checked = upto
            avail = availability(mask)
            ev_avail = avail[_EVAC_IDX]
            if not ev_avail.any():
                stay = 1.0
            else:
                assert U_sub is not None
                u = U_sub[u_pos[i]]
                P[i, _EVENT_TO_ACTION[_EVAC_IDX]] = (1.0 - stay) * _softmax(u[_EVAC_IDX], ev_avail)
            wait = st.action if st.action in mask else Action.WAIT_AND_SEE
            if wait not in mask:
                wait = mask.allowed[0]
            P[i, ACTION_INDEX[wait]] += stay

    def _p_insure(self, o: Observation) -> float:
        c = self.rules.cfg
        thr = c.insure_threshold * (1.0 + 10.0 * o.premium / max(o.income, 1.0))
        return _p_above(self.rules.threat(o) + (0.25 if o.insured else 0.0) - thr, c.mit_noise_sd)

    def _p_move(self, o: Observation) -> float:
        c = self.rules.cfg
        if o.lost_home_this_year:
            return float(c.move_after_loss_p)
        return float(c.move_p) * _p_above(self.rules.threat(o) - c.move_threshold, c.mit_noise_sd)

    # ----------------------------------------------------------------- state

    def commit(self, obs: Sequence[Observation], actions: Sequence[Action]) -> None:
        """Tell the anchor what each household actually did."""
        for o, a in zip(obs, actions, strict=True):
            if o.kind is DecisionKind.EVENT and a is not Action.NONE:
                st = self._state.get((o.agent_id, o.year, o.event_index))
                if st is not None:
                    st.action = a


def _p_above(margin: float, sd: float) -> float:
    """P(margin + N(0, sd) > 0)."""
    if sd <= 0:
        return float(margin > 0)
    return float(ndtr(margin / sd))


def kl(logp: np.ndarray, prior: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """KL(policy || anchor) per row, in nats, over the allowed actions."""
    m = mask.astype(bool)
    lp = np.where(m, logp, 0.0)
    return np.where(m, np.exp(lp) * (lp - prior), 0.0).sum(axis=1)
