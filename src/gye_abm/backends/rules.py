"""Rule-based baseline: PMT for yearly choices, PADM for evacuation.

* Mitigation (Protection Motivation Theory): act when perceived threat times
  perceived efficacy exceeds a threshold that grows with cost relative to income.
* Evacuation (Protective Action Decision Model): once warning plus environmental
  and social cues pass a per-type threshold, leave with a per-tick hazard whose
  mean "wait and see" delay is set per agent type and shrinks when flames are
  visible (so the delay is geometric with a type-specific mean).

All parameters live in :class:`gye_abm.config.RulesConfig`. Deterministic given
the generator; each call draws a fixed number of uniforms.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from gye_abm.agents.actions import (
    ACTIONS_BY_KIND,
    Action,
    ActionMask,
    DecisionKind,
    WarningLevel,
)
from gye_abm.agents.observation import Observation
from gye_abm.backends.base import BaseBackend, Decision
from gye_abm.config import RulesConfig

_WARN_NAMES = {
    WarningLevel.NONE: "none",
    WarningLevel.READY: "ready",
    WarningLevel.SET: "set",
    WarningLevel.GO: "go",
}
_MIT_ACTIONS = ACTIONS_BY_KIND[DecisionKind.MITIGATION]


class RuleBackend(BaseBackend):
    name = "rules"

    def __init__(self, cfg: RulesConfig, smoke_radius: float) -> None:
        self.cfg = cfg
        self.smoke_radius = float(smoke_radius)
        self._defend_memo: dict[tuple[int, int, int | None], bool] = {}
        self._memo_year: int | None = None

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "params": self.cfg.model_dump()}

    # ------------------------------------------------------------------ shared

    def threat(self, o: Observation) -> float:
        c = self.cfg
        p = o.profile
        recent = min(o.fires_nearby(within_years=3), 2) / 2.0
        t = (p.risk_perception / 5.0) * (
            1.0 + c.threat_exp_w * float(p.prior_fire_exp) + c.threat_recent_w * recent
        )
        t *= 1.0 + c.threat_social_w * o.share_neighbors_mitigated
        if o.ever("lost_home"):
            t += 0.5
        return t

    def decide(self, obs: Observation, mask: ActionMask, rng: np.random.Generator) -> Decision:
        if obs.kind is DecisionKind.MITIGATION:
            return self._mitigation(obs, mask, rng)
        if obs.kind is DecisionKind.INSURANCE:
            return self._insurance(obs, mask, rng)
        if obs.kind is DecisionKind.TENURE:
            return self._tenure(obs, mask, rng)
        return self._event(obs, mask, rng)

    # ------------------------------------------------------------- yearly (PMT)

    def _mitigation(self, o: Observation, mask: ActionMask, rng: np.random.Generator) -> Decision:
        c = self.cfg
        noise = rng.normal(0.0, c.mit_noise_sd, size=len(_MIT_ACTIONS))
        T = self.threat(o)
        savings = 0.0
        if o.insured and o.ds_level == 0:
            savings = max(o.premium - o.premium_if_mitigated, 0.0) * c.insurance_horizon_years
        best, best_score = Action.NO_ACTION, 0.0
        for i, a in enumerate(_MIT_ACTIONS):
            if a is Action.NO_ACTION or a not in mask:
                continue
            cost = o.prices.get(str(a), 0.0)
            if a in (Action.DS_BASIC, Action.DS_FULL):
                cost = max(cost - savings, 0.0)
            thr = c.mit_threshold * (1.0 + c.mit_cost_k * cost / max(o.income, 1.0))
            score = T * c.efficacy[str(a)] - thr + noise[i]
            if score > best_score:
                best, best_score = a, score
        return Decision(best, meta={"threat": round(T, 4)})

    def _insurance(self, o: Observation, mask: ActionMask, rng: np.random.Generator) -> Decision:
        u = rng.normal(0.0, self.cfg.mit_noise_sd)
        if Action.INSURE not in mask:
            return Decision(Action.NO_INSURE)
        burden = o.premium / max(o.income, 1.0)
        t = self.threat(o) + (0.25 if o.insured else 0.0) + u
        thr = self.cfg.insure_threshold * (1.0 + 10.0 * burden)
        return Decision(Action.INSURE if t > thr else Action.NO_INSURE)

    def _tenure(self, o: Observation, mask: ActionMask, rng: np.random.Generator) -> Decision:
        u1, u2 = rng.random(2)
        if o.lost_home_this_year:
            return Decision(Action.MOVE if u1 < self.cfg.move_after_loss_p else Action.STAY)
        t = self.threat(o) + rng.normal(0.0, self.cfg.mit_noise_sd)
        move = t > self.cfg.move_threshold and u2 < self.cfg.move_p
        return Decision(Action.MOVE if move else Action.STAY)

    # ----------------------------------------------------------- event (PADM)

    def cue_score(self, o: Observation) -> float:
        c = self.cfg
        prox = 0.0
        if o.dist_to_fire is not None and self.smoke_radius > 0:
            prox = max(0.0, 1.0 - o.dist_to_fire / self.smoke_radius)
        return (
            c.warn_w[_WARN_NAMES[o.warning]]
            + c.smoke_w * o.smoke_visible
            + c.flame_w * o.flames_visible
            + c.social_w * o.share_neighbors_evacuated
            + c.proximity_w * prox
            + c.exp_w * o.profile.prior_fire_exp
        )

    def evac_threshold(self, o: Observation) -> float:
        thr = self.cfg.evac_threshold[o.profile.agent_type]
        if o.profile.familiarity is not None:
            thr *= 1.0 - 0.08 * (o.profile.familiarity - 1)
        return thr

    def mean_delay(self, o: Observation) -> float:
        m = self.cfg.mean_delay_ticks[o.profile.agent_type]
        if o.profile.familiarity is not None:
            m *= 1.0 + 0.1 * (3 - o.profile.familiarity)
        if o.flames_visible:
            m *= self.cfg.flame_delay_mult
        return max(m, 0.1)

    def _wants_to_defend(self, o: Observation, u: float) -> bool:
        p = o.profile
        able = (
            p.agent_type in ("homeowner", "second_home")
            and not p.mobility_limit
            and p.hh_size >= 2
            and o.ds_level == 2
        )
        if not able:
            return False
        if self._memo_year != o.year:
            self._defend_memo.clear()
            self._memo_year = o.year
        key = (o.agent_id, o.year, o.event_index)
        if key not in self._defend_memo:
            self._defend_memo[key] = u < self.cfg.defend_p
        return self._defend_memo[key]

    def _route(self, o: Observation, mask: ActionMask, u: float) -> Action:
        p_off = (
            self.cfg.official_route_p_tourist
            if o.profile.agent_type == "tourist"
            else self.cfg.official_route_p_resident
        )
        if Action.EVACUATE_OFFICIAL in mask and u < p_off:
            return Action.EVACUATE_OFFICIAL
        return Action.EVACUATE_OWN

    def _event(self, o: Observation, mask: ActionMask, rng: np.random.Generator) -> Decision:
        u_go, u_route, u_def, u_early = rng.random(4)
        if mask.allowed == (Action.NONE,):
            return Decision(Action.NONE)
        if o.defending and Action.DEFEND in mask:
            return Decision(Action.DEFEND)
        p = o.profile
        if (
            self.cfg.shelter_when_trapped
            and o.flames_visible
            and p.mobility_limit
            and not p.has_vehicle
            and Action.SHELTER_IN_PLACE in mask
        ):
            return Decision(Action.SHELTER_IN_PLACE)

        cue = self.cue_score(o)
        thr = self.evac_threshold(o)
        wait = Action.PREPARE if Action.PREPARE in mask else Action.WAIT_AND_SEE
        meta = {"cue": round(cue, 4), "threshold": round(thr, 4)}
        if cue >= thr:
            if Action.DEFEND in mask and self._wants_to_defend(o, u_def):
                return Decision(Action.DEFEND, meta=meta)
            hazard = 1.0 - math.exp(-1.0 / self.mean_delay(o))
            if u_go < hazard:
                return Decision(self._route(o, mask, u_route), meta=meta)
            return Decision(wait, meta=meta)
        if cue >= self.cfg.prepare_frac * thr:
            if (
                Action.LEAVE_EARLY in mask
                and cue >= self.cfg.leave_early_threshold
                and u_early < 1.0 - math.exp(-1.0 / (2.0 * self.mean_delay(o)))
            ):
                return Decision(Action.LEAVE_EARLY, meta=meta)
            return Decision(wait, meta=meta)
        return Decision(Action.WAIT_AND_SEE, meta=meta)
