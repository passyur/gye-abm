"""The Mesa model: yearly adaptation loop with nested fire events.

One year (``step``):
  1. rebuild last year's losses; land manager treats fuels; landlord requirement
  2. insurer re-prices and may non-renew; tourists for the season are drawn
  3. yearly decisions (mitigation, insurance) through the backend
  4. code enforcement
  5. fire season: Poisson ignitions, each run as an event (sub-hour ticks)
  6. year-end tenure decisions (stay / move) and exogenous turnover

The backend is touched only through ``decide_batch``. Every other random draw
comes from a stream addressed by (purpose, year, event, slot), so swapping the
backend never moves the landscape, population, ignitions, weather or fire field.
"""

from __future__ import annotations

import copy
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import mesa
import numpy as np
from scipy import ndimage, sparse
from scipy.spatial import cKDTree

from gye_abm.agents.actions import (
    DS_LEVELS,
    EVACUATE_ACTIONS,
    KINDS_BY_TYPE,
    Action,
    ActionMask,
    DecisionKind,
    WarningLevel,
    build_mask,
)
from gye_abm.agents.household import AGENT_CLASSES, Household
from gye_abm.agents.observation import _EMPTY, MemoryEntry, Observation, PolicyContext
from gye_abm.agents.population import (
    assign_tenure,
    draw_household,
    draw_insured,
    draw_tourist,
    tourist_group_rate,
)
from gye_abm.backends import BaseBackend, make_backend
from gye_abm.backends.base import check_decision
from gye_abm.backends.oracle import OracleBackend, TrueFire
from gye_abm.config import Config
from gye_abm.metrics.outcomes import Recorder
from gye_abm.metrics.reward import RewardLedger
from gye_abm.policy.actors import Insurer, Landlords, LandManager
from gye_abm.policy.levers import (
    cost_to_upgrade,
    gross_prices,
    landlords_eligible,
    net_prices,
    policy_context,
    subsidy_eligible,
)
from gye_abm.seeding import Seeds, Stream
from gye_abm.world.fire import (
    BURNING,
    UNBURNED,
    CAFireModel,
    mitigation_multiplier,
    run_config,
    start_patch,
)
from gye_abm.world.landscape import KIND_LODGING, Landscape, generate_landscape
from gye_abm.world.traffic import Traffic, choose_route
from gye_abm.world.warnings import WarningSystem

log = logging.getLogger(__name__)

RESIDENT_TYPES = ("homeowner", "renter", "second_home")
EVENT_COSTS = ("structure", "harm", "evacuation")
_WARN_LEVELS: tuple[WarningLevel, ...] = (
    WarningLevel.NONE,
    WarningLevel.READY,
    WarningLevel.SET,
    WarningLevel.GO,
)


@dataclass
class YearLedger:
    private_spend: float = 0.0
    public_spend: float = 0.0
    subsidies_paid: float = 0.0
    inspections: int = 0
    nonrenewals: int = 0
    moves: int = 0
    turnover: int = 0
    landlord_upgrades: int = 0
    code_upgrades: int = 0
    events: int = 0
    destroyed: int = 0
    decisions: int = 0
    persons_harmed: int = 0
    evacuations: int = 0
    move_cost: float = 0.0


@dataclass
class EventTrace:
    """Exogenous inputs of one event, recorded for the backend-swap identity test."""

    year: int
    event: int
    ignition: tuple[int, int]
    wind_dir_deg: float
    present_slots: tuple[int, ...] = field(default_factory=tuple)


class GYEModel(mesa.Model):
    def __init__(self, cfg: Config, backend: BaseBackend | None = None) -> None:
        super().__init__(rng=cfg.seed)
        self.cfg = cfg
        self.seeds = Seeds(cfg.seed)
        self.land: Landscape = generate_landscape(cfg.landscape, cfg.fire, seed=cfg.seed)
        self.fire_model = CAFireModel(
            self.land.fuel,
            self.land.elevation,
            self.land.cell_size_m,
            cfg.fire,
            road=self.land.road,
        )
        # run events spread with their own settings (opt-in: event.run_probability)
        self.run_fire_model: CAFireModel | None = None
        if any(v > 0 for v in cfg.event.run_probability.values()):
            self.run_fire_model = CAFireModel(
                self.land.fuel,
                self.land.elevation,
                self.land.cell_size_m,
                run_config(cfg.fire),
                road=self.land.road,
            )
        self.backend: BaseBackend = backend or make_backend(cfg)
        self.spec = cfg.pop_spec
        self.year = 0
        self.tick_minutes = cfg.event.tick_minutes

        L = self.land
        n = L.n_structures
        self.struct_ds = np.zeros(n, np.int8)
        self.struct_hardened = np.zeros(n, bool)
        self.struct_destroyed = np.zeros(n, bool)  # destroyed this year, rebuilt next
        self.struct_risk = L.cell_risk[L.struct_rc[:, 0], L.struct_rc[:, 1]].astype(float)
        self.treated_year = np.full(L.shape, -1, np.int32)
        self.burn_year = np.full(L.shape, -10_000, np.int32)
        self.insurer = Insurer(cfg.insurer, cfg.policy)
        self.land_manager = LandManager(cfg.land_manager)
        self.landlords = Landlords(cfg.landlords, cfg.policy)

        # ---- residences, tenure, landlords
        res_ids = np.flatnonzero(L.struct_kind != KIND_LODGING)
        tenure = assign_tenure(len(res_ids), self.spec, self.seeds.rng(Stream.POPULATION, 0))
        self.struct_tenure = np.array(["lodging"] * n, dtype=object)
        self.struct_tenure[res_ids] = tenure
        if self.spec.initial_ds_p[0] < 1.0:
            ds_rng = self.seeds.rng(Stream.POPULATION, 3)
            self.struct_ds[res_ids] = ds_rng.choice(3, size=len(res_ids), p=self.spec.initial_ds_p)
        ll_rng = self.seeds.rng(Stream.POPULATION, 1)
        self.struct_landlord = np.where(
            self.struct_tenure == "renter",
            ll_rng.integers(self.spec.renter_extra.n_landlords, size=n),
            -1,
        )
        cov = self.seeds.rng(Stream.POLICY, 0).random(n)
        self.rental_covered = (self.struct_tenure == "renter") & (
            cov < cfg.policy.landlord.share_covered
        )
        self.tourist_rate = tourist_group_rate(self.spec, list(tenure))

        # ---- social network over structures (for mitigation cues)
        self._struct_adj = self._adjacency(L.struct_rc, cfg.social.radius, Stream.SOCIAL, 0)
        self._struct_deg = np.asarray(self._struct_adj.sum(axis=1)).ravel()

        # ---- households
        self.residents: dict[int, Household] = {}
        for s in res_ids.tolist():
            self._new_resident(int(s), Stream.POPULATION, 2, int(s), year=0)
        self.tourists: list[Household] = []

        self.recorder = Recorder(
            {
                "seed": cfg.seed,
                "backend": self.backend.name,
                "policy": cfg.policy.name,
                "template": cfg.landscape.template,
                "weather": cfg.weather,
                "tick_minutes": self.tick_minutes,
            }
        )
        self.traces: list[EventTrace] = []
        self._event_costs: list[dict[str, Any]] = []  # per household, last event
        self._worry_before: list[float] = []  # per household, going into the last event
        self._run_start_cells = 0  # cells of the established fire a run event starts from
        self._run_cleared = 0  # people gone before a run starts
        self._away: tuple[np.ndarray, np.ndarray] | None = None  # gradient of distance to town
        self._ctx_cache: dict[tuple[str, int], PolicyContext] = {}
        self.ledger = YearLedger()
        self.reward = RewardLedger(cfg.reward)
        self.n_decisions = 0  # run totals, for cost per decision
        self.decide_seconds = 0.0

    # ================================================================ helpers

    def backend_info(self) -> dict[str, Any]:
        return self.backend.info()

    def _adjacency(
        self, rc: np.ndarray, radius: float, stream: Stream, *index: int
    ) -> sparse.csr_matrix:
        n = len(rc)
        if n == 0:
            return sparse.csr_matrix((0, 0))
        pairs = cKDTree(rc).query_pairs(radius, output_type="ndarray")
        rows = np.concatenate([pairs[:, 0], pairs[:, 1]]) if len(pairs) else np.empty(0, int)
        cols = np.concatenate([pairs[:, 1], pairs[:, 0]]) if len(pairs) else np.empty(0, int)
        k = self.cfg.social.long_ties
        if k > 0 and n > 1:
            g = self.seeds.rng(stream, *index, 1)
            src = np.repeat(np.arange(n), k)
            dst = g.integers(n, size=n * k)
            ok = src != dst
            rows = np.concatenate([rows, src[ok], dst[ok]])
            cols = np.concatenate([cols, dst[ok], src[ok]])
        data = np.ones(len(rows), np.float32)
        A = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
        A.data[:] = 1.0
        return A

    @staticmethod
    def _share(A: sparse.csr_matrix, x: np.ndarray, deg: np.ndarray | None = None) -> np.ndarray:
        d = np.asarray(A.sum(axis=1)).ravel() if deg is None else deg
        num = A @ x.astype(np.float32, copy=False)
        return np.divide(num, d, out=np.zeros_like(num, dtype=np.float64), where=d > 0)

    def _new_resident(self, s: int, stream: Stream, *index: int, year: int) -> Household:
        t = str(self.struct_tenure[s])
        rng = self.seeds.rng(stream, *index)
        attrs = draw_household(t, self.spec, rng)
        insured = draw_insured(t, self.spec, rng)
        rc = self.land.struct_rc[s]
        ll = int(self.struct_landlord[s]) if self.struct_landlord[s] >= 0 else None
        agent = AGENT_CLASSES[t](
            self,
            slot=s,
            attrs=attrs,
            location=(int(rc[0]), int(rc[1])),
            structure_id=s,
            landlord_id=ll,
            insured=insured,
            year_joined=year,
        )
        self.residents[s] = agent
        return agent

    def _ctx(self, agent_type: str, income_band: int) -> PolicyContext:
        key = (agent_type, income_band)
        if key not in self._ctx_cache:
            self._ctx_cache[key] = policy_context(self.cfg.policy, agent_type, income_band)
        return self._ctx_cache[key]

    def _income(self, a: Household) -> float:
        return float(self.cfg.costs.income_by_band[a.attrs.income_band - 1])

    def _premiums(self, a: Household) -> tuple[float, float]:
        if a.agent_type == "renter":
            p = self.cfg.insurer.renters_premium
            return p, p
        if a.structure_id < 0 or a.agent_type == "tourist":
            return 0.0, 0.0
        s = a.structure_id
        risk = float(self.struct_risk[s])
        return (
            self.insurer.premium(risk, int(self.struct_ds[s])),
            self.insurer.premium(risk, max(int(self.struct_ds[s]), 1)),
        )

    def _ds(self, a: Household) -> tuple[int, bool]:
        if a.structure_id < 0:
            return 0, False
        return int(self.struct_ds[a.structure_id]), bool(self.struct_hardened[a.structure_id])

    def _obs(self, a: Household, kind: DecisionKind, **cues: Any) -> Observation:
        ds, hard = self._ds(a)
        prem, prem_mit = self._premiums(a)
        prices: dict[str, float] = {}
        if kind is DecisionKind.MITIGATION:
            gross = gross_prices(a.agent_type, ds, a.attrs.property_manager, self.cfg.costs)
            eligible = subsidy_eligible(a.agent_type, a.attrs.income_band, self.cfg.policy)
            prices = net_prices(gross, eligible, self.cfg.policy)
        return Observation(
            agent_id=a.unique_id,
            slot=a.slot,
            kind=kind,
            year=self.year,
            event_index=cues.pop("event_index", None),
            tick=cues.pop("tick", None),
            tick_minutes=self.tick_minutes,
            profile=a.profile,
            income=self._income(a),
            ds_level=ds,
            hardened=hard,
            go_bag=a.go_bag,
            insured=a.insured,
            insurable=a.insurable,
            prepared=a.ev.prepared,
            defending=a.ev.defending,
            location=a.location,
            memory=tuple(a.memory),
            weather=self.cfg.weather,
            policy=self._ctx(a.agent_type, a.attrs.income_band),
            prices=prices,
            premium=prem,
            premium_if_mitigated=prem_mit,
            lost_home_this_year=a.lost_home_this_year,
            **cues,
        )

    def _init_decision_rng(self, a: Household) -> np.random.Generator:
        g = self.seeds.rng(Stream.BACKEND, self.year, a.slot)
        a.decision_rng = g
        return g

    def _decide(
        self,
        agents: Sequence[Household],
        obs: list[Observation],
        masks: list[ActionMask],
        event: int | None = None,
    ) -> list[Action]:
        if not obs:
            return []
        rngs = [
            a.decision_rng if a.decision_rng is not None else self._init_decision_rng(a)
            for a in agents
        ]
        t0 = time.perf_counter()
        decisions = self.backend.decide_batch(obs, masks, rngs)
        self.decide_seconds += time.perf_counter() - t0
        self.n_decisions += len(obs)
        out = []
        mode = self.cfg.output.decision_log
        for a, o, m, d in zip(agents, obs, masks, decisions, strict=True):
            check_decision(d, m, self.backend.name)
            out.append(d.action)
            self.ledger.decisions += 1
            log_it = mode == "all" or (
                mode == "changes"
                and (o.kind is not DecisionKind.EVENT or d.action != a.ev.last_action)
            )
            if log_it:
                self.recorder.decisions.append(
                    {
                        "year": self.year,
                        "event": event,
                        "tick": o.tick,
                        "slot": a.slot,
                        "agent_id": a.unique_id,
                        "agent_type": a.agent_type,
                        "kind": str(o.kind),
                        "action": str(d.action),
                        "n_allowed": len(m),
                        "backend": self.backend.name,
                        "decision_source": d.meta.get("source"),
                        "rationale": d.rationale,
                    }
                )
        return out

    # ============================================================== the year

    def run(self, years: int | None = None) -> None:
        for _ in range(years if years is not None else self.cfg.time.years):
            self.step()

    def step(self) -> None:
        cfg, y = self.cfg, self.year
        self.ledger = YearLedger()
        self._year_start(y)
        self._draw_tourists(y)
        residents = [self.residents[s] for s in sorted(self.residents)]
        for a in residents:
            a.decision_rng = None
        for a in self.tourists:
            a.decision_rng = None

        # ---- yearly decisions
        mit_share = self._share(self._struct_adj, self.struct_ds >= 1, self._struct_deg)
        for kind in (DecisionKind.MITIGATION, DecisionKind.INSURANCE):
            agents = [a for a in residents if kind in KINDS_BY_TYPE[a.agent_type]]
            obs, masks = [], []
            for a in agents:
                ds, hard = self._ds(a)
                obs.append(self._obs(a, kind, share_neighbors_mitigated=float(mit_share[a.slot])))
                masks.append(build_mask(kind, a.mask_state(ds, hard)))
            actions = self._decide(agents, obs, masks)
            for a, act in zip(agents, actions, strict=True):
                self._apply_yearly(a, act)
        for a in residents:
            if a.insured:
                self.reward.charge(a.unique_id, a.agent_type, self._premiums(a)[0], "premium")

        self._enforce_code(y)
        self.ledger.public_spend += (
            cfg.policy.warnings.program_cost + cfg.policy.tourist_alerts.program_cost
        )

        # ---- fire season
        w = cfg.weather_preset
        n_ign = int(
            self.seeds.rng(Stream.FIRE, y, 0).poisson(
                cfg.event.ignition_rate * w.ignition_rate_mult
            )
        )
        if cfg.event.ignitions_per_season is not None:
            n_ign = cfg.event.ignitions_per_season
        for e in range(n_ign):
            if cfg.output.oracle_regret:
                twin = self._oracle_twin()
                self.run_event(y, e)
                twin.run_event(y, e)
                self._record_regret(y, e, twin)
            else:
                self.run_event(y, e)
        self.ledger.events = n_ign

        # ---- year end: tenure decisions and turnover
        self._year_end(y)
        self._record_year(y)
        self.year += 1
        self.steps += 1

    def _year_start(self, y: int) -> None:
        cfg = self.cfg
        # rebuild last year's losses without mitigation
        self.struct_ds[self.struct_destroyed] = 0
        self.struct_hardened[self.struct_destroyed] = False
        self.struct_destroyed[:] = False
        self.land_manager.treat(
            self.land.fuel,
            self.land.dist_to_developed,
            self.treated_year,
            y,
            self.seeds.rng(Stream.LAND_MANAGER, y),
        )
        # landlord mitigation requirement
        req = DS_LEVELS.index(cfg.policy.landlord.required_ds)
        need = self.rental_covered & (self.struct_ds < req)
        for s in np.flatnonzero(need).tolist():
            cost = cost_to_upgrade(int(self.struct_ds[s]), req, cfg.costs)
            self._pay(cost, landlord=True)
            self.struct_ds[s] = req
            self.ledger.landlord_upgrades += 1
        # insurer and agent updates
        for a in self.residents.values():
            if y > 0:
                a.attrs.years_in_area += 1
            rp = a.attrs.risk_perception
            a.attrs.risk_perception = rp - cfg.adaptation.rp_decay * (rp - a.baseline_rp)
            a.asked_landlord = False
            a.lost_home_this_year = False
            if a.agent_type in ("homeowner", "second_home"):
                s = a.structure_id
                ok = self.insurer.renews(float(self.struct_risk[s]), int(self.struct_ds[s]))
                if a.insured and not ok:
                    self.ledger.nonrenewals += 1
                    a.insured = False
                a.insurable = ok
            a.profile = a.make_profile()

    def _pay(self, gross: float, *, eligible: bool = False, landlord: bool = False) -> float:
        """Split a mitigation cost between the payer and the subsidy program."""
        share = self.cfg.policy.subsidy.share
        subsidised = eligible or (landlord and landlords_eligible(self.cfg.policy))
        public = gross * share if subsidised else 0.0
        self.ledger.public_spend += public
        self.ledger.subsidies_paid += public
        self.ledger.private_spend += gross - public
        return gross - public

    def _apply_yearly(self, a: Household, act: Action) -> None:
        s = a.structure_id
        if act in (Action.DS_BASIC, Action.DS_FULL, Action.HARDEN):
            gross = gross_prices(
                a.agent_type, int(self.struct_ds[s]), a.attrs.property_manager, self.cfg.costs
            )[str(act)]
            paid = self._pay(
                gross, eligible=subsidy_eligible(a.agent_type, a.attrs.income_band, self.cfg.policy)
            )
            self.reward.charge(a.unique_id, a.agent_type, paid, "mitigation")
            if act is Action.DS_BASIC:
                self.struct_ds[s] = max(int(self.struct_ds[s]), 1)
            elif act is Action.DS_FULL:
                self.struct_ds[s] = 2
            else:
                self.struct_hardened[s] = True
        elif act is Action.GO_BAG:
            a.go_bag = True
            self.ledger.private_spend += self.cfg.costs.go_bag
            self.reward.charge(a.unique_id, a.agent_type, self.cfg.costs.go_bag, "mitigation")
        elif act is Action.ASK_LANDLORD:
            a.asked_landlord = True
            u = float(self.seeds.rng(Stream.LANDLORD, self.year, s).random())
            if self.landlords.complies(u) and self.struct_ds[s] < 1:
                self._pay(cost_to_upgrade(int(self.struct_ds[s]), 1, self.cfg.costs), landlord=True)
                self.struct_ds[s] = 1
                self.ledger.landlord_upgrades += 1
        elif act is Action.INSURE:
            a.insured = True
        elif act is Action.NO_INSURE:
            a.insured = False

    def _enforce_code(self, y: int) -> None:
        code = self.cfg.policy.code
        req = DS_LEVELS.index(code.required_ds)
        if req == 0 or code.enforcement_p <= 0:
            return
        applies = np.isin(self.struct_tenure, ["homeowner", "second_home"])
        if code.applies_to_rentals:
            applies |= self.struct_tenure == "renter"
        u = self.seeds.rng(Stream.POLICY, 1, y).random(len(applies))
        inspected = applies & (u < code.enforcement_p)
        self.ledger.inspections += int(inspected.sum())
        self.ledger.public_spend += code.inspection_cost * int(inspected.sum())
        for s in np.flatnonzero(inspected & (self.struct_ds < req)).tolist():
            cost = cost_to_upgrade(int(self.struct_ds[s]), req, self.cfg.costs)
            self.ledger.private_spend += cost
            owner = self.residents.get(s)
            if owner is not None and owner.agent_type in ("homeowner", "second_home"):
                self.reward.charge(owner.unique_id, owner.agent_type, cost, "mitigation")
            self.struct_ds[s] = req
            self.ledger.code_upgrades += 1

    def _draw_tourists(self, y: int) -> None:
        for t in self.tourists:
            t.remove()
        self.tourists = []
        n = int(self.seeds.rng(Stream.TOURISTS, y).poisson(self.tourist_rate))
        L = self.land
        lodging = np.flatnonzero(L.struct_kind == KIND_LODGING)
        ta = self.cfg.policy.tourist_alerts
        n_struct = L.n_structures
        for i in range(n):
            g = self.seeds.rng(Stream.TOURISTS, y, i + 1)
            in_lodging = (g.random() < self.spec.tourist.lodging_share and len(lodging)) or not len(
                L.campsites
            )
            if in_lodging and len(lodging):
                s = int(lodging[g.integers(len(lodging))])
                loc = (int(L.struct_rc[s, 0]), int(L.struct_rc[s, 1]))
                kind = "lodging"
            else:
                c = L.campsites[g.integers(len(L.campsites))]
                s, loc, kind = -1, (int(c[0]), int(c[1])), "camp"
            attrs = draw_tourist(self.spec, g, kind)
            if ta.lodging_briefing and kind == "lodging" and attrs.familiarity is not None:
                attrs.familiarity = min(5, attrs.familiarity + ta.briefing_familiarity_add)
            t = AGENT_CLASSES["tourist"](
                self, slot=n_struct + i, attrs=attrs, location=loc, structure_id=s, year_joined=y
            )
            self.tourists.append(t)

    def _year_end(self, y: int) -> None:
        residents = [self.residents[s] for s in sorted(self.residents)]
        agents = [a for a in residents if DecisionKind.TENURE in KINDS_BY_TYPE[a.agent_type]]
        obs, masks = [], []
        for a in agents:
            ds, hard = self._ds(a)
            obs.append(self._obs(a, DecisionKind.TENURE))
            masks.append(build_mask(DecisionKind.TENURE, a.mask_state(ds, hard)))
        actions = self._decide(agents, obs, masks)
        movers = {a.slot for a, act in zip(agents, actions, strict=True) if act is Action.MOVE}
        self.ledger.moves = len(movers)
        rates = {"homeowner": self.spec.owner_turnover, "renter": self.spec.renter_turnover}
        move_cost = self.cfg.costs.move_cost
        for a in residents:
            u = float(self.seeds.rng(Stream.TURNOVER, y, a.slot).random())
            exo = u < rates.get(a.agent_type, self.spec.owner_turnover)
            if a.slot in movers:
                cost = move_cost.get(a.agent_type, 0.0)
                self.reward.charge(a.unique_id, a.agent_type, cost, "move")
                self.ledger.move_cost += cost
            if a.slot in movers or exo:
                self.reward.exit(
                    a.unique_id, a.agent_type, "move" if a.slot in movers else "turnover"
                )
                self.ledger.turnover += 1
                a.remove()
                self._new_resident(a.slot, Stream.TURNOVER, y, a.slot, 1, year=y + 1)
        for t in self.tourists:
            self.reward.exit(t.unique_id, t.agent_type, "season_end")

    # ============================================================= the event

    def _ignition(self, y: int, e: int) -> tuple[int, int]:
        g = self.seeds.rng(Stream.FIRE, y, e + 1, 0)
        ec = self.cfg.event
        d = self.land.dist_to_developed
        cand = (
            (self.land.fuel > 0)
            & ~self.land.road
            & (d >= ec.ignition_min_dist_cells)
            & (d <= ec.ignition_max_dist_cells)
        )
        idx = np.flatnonzero(cand)
        flat = int(idx[g.integers(len(idx))])
        r, c = divmod(flat, self.land.shape[1])
        return int(r), int(c)

    def _is_run(self, y: int, e: int) -> bool:
        """Whether this event is a run, from its own draw (other streams are unaffected)."""
        p = self.cfg.event.run_probability.get(self.cfg.weather, 0.0)
        if p <= 0:
            return False
        return bool(self.seeds.rng(Stream.FIRE, y, e + 1, 2).random() < p)

    def _run_centre(self, ign: tuple[int, int], radius: float) -> tuple[float, float]:
        """Centre of a run's established fire: ``radius`` cells from the ignition point, away
        from development (up the slope of distance to it), so its near edge is at ``ign``."""
        if self._away is None:
            g = np.gradient(self.land.dist_to_developed.astype(np.float64))
            self._away = (np.asarray(g[0]), np.asarray(g[1]))
        gr, gc = self._away
        v = np.array([gr[ign], gc[ign]])
        n = float(np.hypot(*v))
        if n == 0:  # flat distance (no development): stay put
            return float(ign[0]), float(ign[1])
        return float(ign[0] + radius * v[0] / n), float(ign[1] + radius * v[1] / n)

    def _scar_multiplier(self, y: int) -> np.ndarray:
        f = self.cfg.fire
        age = (y - self.burn_year).astype(np.float32)
        rec = np.clip(age / max(f.scar_recovery_years, 1), 0.0, 1.0)
        return (f.scar_factor + (1.0 - f.scar_factor) * rec).astype(np.float32)

    def _oracle_twin(self) -> GYEModel:
        """A copy of the model, as it stands before an event, with the oracle deciding.

        Both then face the same fire in the same state, so the cost difference is the
        regret of this backend's event decisions. The copy has its own generators and
        records, so the run itself is unchanged (tested)."""
        shared = (
            self.land,
            self.fire_model,
            self.run_fire_model,
            self.cfg,
            self.seeds,
            self.spec,
            self.traces,
            self._struct_adj,
            self._struct_deg,
            self.insurer,
            self.land_manager,
            self.landlords,
            self._ctx_cache,
            self._away,
        )
        memo: dict[int, Any] = {id(x): x for x in shared}
        memo[id(self.backend)] = OracleBackend(self.cfg.event)
        memo[id(self.recorder)] = Recorder({})
        twin = copy.deepcopy(self, memo)
        twin.traces = []
        return twin

    def _record_regret(self, y: int, e: int, twin: GYEModel) -> None:
        for mine, best in zip(self._event_costs, twin._event_costs, strict=True):
            assert mine["slot"] == best["slot"] and mine["present"] == best["present"]
            if not (mine["present"] and mine["aware"]):
                continue
            self.recorder.regret.append(
                {
                    "year": y,
                    "event": e,
                    "slot": mine["slot"],
                    "agent_type": mine["agent_type"],
                    "persons": mine["persons"],
                    **{f"cost_{k}": mine[k] for k in EVENT_COSTS},
                    **{f"oracle_{k}": best[k] for k in EVENT_COSTS},
                }
            )

    def run_event(self, y: int, e: int) -> dict[str, Any]:
        cfg, L, ec = self.cfg, self.land, self.cfg.event
        R, C = L.shape
        w = cfg.weather_preset
        ign = self._ignition(y, e)
        mit = mitigation_multiplier(
            L.shape, L.struct_rc, self.struct_ds, self.struct_hardened, cfg.fire
        )
        treat = self.land_manager.multiplier(self.treated_year, y) * self._scar_multiplier(y)
        run = self._is_run(y, e)
        fm = self.run_fire_model if (run and self.run_fire_model is not None) else self.fire_model
        recept = fm.receptivity(fm.moisture_factor(L.moisture_offset, w), mit, treat)
        state = fm.new_state(np.array([ign]), recept, w, self.seeds.rng(Stream.FIRE, y, e + 1, 1))
        self._run_start_cells = 0
        centre = (float(ign[0]), float(ign[1]))
        radius: float = 0.0
        if run:
            if ec.run_start_ha:
                g = self.seeds.rng(Stream.FIRE, y, e + 1, 3)
                ha = float(ec.run_start_ha[g.integers(len(ec.run_start_ha))])
                radius = float(np.sqrt(ha * 1e4 / L.cell_size_m**2 / np.pi))
                centre = self._run_centre(ign, radius)
                keep = L.dist_to_developed >= max(ec.ignition_min_dist_cells - 2, 1)
                self._run_start_cells = start_patch(state, centre, radius, fm.burn_ticks, keep)
            else:
                radius = min(ec.run_start_radius_cells, max(ec.ignition_min_dist_cells - 2, 1))
                self._run_start_cells = start_patch(state, ign, radius, fm.burn_ticks)

        if isinstance(self.backend, OracleBackend):  # the only backend shown the future
            self.backend.begin_event(TrueFire(fm, state, L.roads, ec))

        # ---- who is here
        agents: list[Household] = [
            self.residents[s] for s in sorted(self.residents)
        ] + self.tourists
        n = len(agents)
        # worry going in: the fire itself raises it, so calibration needs the value before
        self._worry_before = [float(a.attrs.risk_perception) for a in agents]
        for a in agents:
            is_here = True
            if a.agent_type == "second_home":
                u = float(self.seeds.rng(Stream.PRESENCE, y, e, a.slot).random())
                is_here = u < (a.attrs.share_present or 0.0)
            a.reset_event(is_here)
            a.ev.prepared = a.go_bag
        self._run_cleared = 0
        if run:  # an established fire has been burning for hours: those close by have gone
            near = radius + ec.run_cleared_cells
            for a in agents:
                (r, c) = a.location
                if a.ev.present and np.hypot(r - centre[0], c - centre[1]) <= near:
                    a.ev.present = False
                    self._run_cleared += 1
        present = np.array([a.ev.present for a in agents])
        self.traces.append(
            EventTrace(y, e, ign, state.wind_dir_deg, tuple(a.slot for a in agents if a.ev.present))
        )
        locs = np.array([a.location for a in agents], dtype=np.int64).reshape(-1, 2)
        flat_loc = locs[:, 0] * C + locs[:, 1]
        types = [a.agent_type for a in agents]
        draws = (
            np.stack([self.seeds.rng(Stream.WARNINGS, y, e, a.slot).random(3) for a in agents])
            if n
            else np.empty((0, 3))
        )
        ws = WarningSystem(cfg.warnings, cfg.policy, locs, types, draws)
        A = self._adjacency(locs, cfg.social.radius, Stream.SOCIAL, y, e + 1)
        A_deg = np.asarray(A.sum(axis=1)).ravel()
        traffic = Traffic(L.roads, ec.vehicle_speed_cells)
        start_node = L.roads.nearest_node[flat_loc] if n else np.empty(0, np.int64)
        min_dist = np.full(n, np.inf)
        threat_tick = np.full(n, -1, np.int64)  # first tick flames came within flame_radius
        struct_cells = L.struct_rc
        destroyed_before = self.struct_destroyed.copy()
        defended_applied = np.zeros(L.n_structures, bool)
        pending: set[int] = set()  # decided to leave, not yet on the road
        official_cache: dict[int, list[int]] = {}
        t_end = 0

        # Precompute per-agent fields invariant during an event.
        mem_tuples = [tuple(a.memory) for a in agents]
        incomes = [self._income(a) for a in agents]
        ctxs = [self._ctx(a.agent_type, a.attrs.income_band) for a in agents]
        prems = [self._premiums(a) for a in agents]
        ds_hards = [self._ds(a) for a in agents]
        active_mask = present.copy()
        departed_present = np.zeros(n, np.float32)
        share_evac = np.zeros(n, np.float64)
        share_evac_dirty = False
        inf_grid = np.full((R, C), np.inf)
        inf_agents = np.full(n, np.inf)
        prev_substep = -1
        prev_burning: np.ndarray | None = None
        prev_any_burning = False
        prev_dist: np.ndarray = inf_grid
        tick_minutes = self.tick_minutes
        weather_name = cfg.weather
        smoke_radius = ec.smoke_radius
        flame_radius = ec.flame_radius
        decide_only_when_aware = ec.decide_only_when_aware

        for tick in range(1, ec.max_ticks + 1):
            t_end = tick
            if state.active:
                fm.step(state)
            if state.substep == prev_substep and prev_burning is not None:
                burning = prev_burning
                any_burning = prev_any_burning
                dist = prev_dist
            else:
                burning = state.status == BURNING
                any_burning = bool(burning.any())
                dist = ndimage.distance_transform_edt(~burning) if any_burning else inf_grid
                prev_substep = state.substep
                prev_burning = burning
                prev_any_burning = any_burning
                prev_dist = dist
            agent_dist = (
                (np.where(present, dist.ravel()[flat_loc], np.inf) if any_burning else inf_agents)
                if n
                else np.empty(0)
            )
            if any_burning and n:
                np.minimum(min_dist, agent_dist, out=min_dist)
                threat_tick[(threat_tick < 0) & (agent_dist <= flame_radius)] = tick
            levels = ws.update(tick, agent_dist)

            # fire arrival: anyone still in place is caught
            if any_burning and n:
                for i in np.flatnonzero(agent_dist <= ec.harm_radius).tolist():
                    ev = agents[i].ev
                    if ev.present and not (ev.on_road or ev.safe or ev.caught or ev.entrapped):
                        ev.caught = True
                        active_mask[i] = False
                        pending.discard(i)

            # cues
            if share_evac_dirty and n:
                share_evac = self._share(A, departed_present, A_deg)
                share_evac_dirty = False
            official_cache.clear()
            batch_agents, batch_obs, batch_masks, batch_idx = [], [], [], []
            if n:
                if decide_only_when_aware:
                    visit = active_mask & (
                        (levels > 0) | (agent_dist <= smoke_radius) | (share_evac > 0)
                    )
                else:
                    visit = active_mask
                for i in np.flatnonzero(visit).tolist():
                    a = agents[i]
                    ev = a.ev
                    lvl = _WARN_LEVELS[int(levels[i])]
                    if lvl > ev.warning:
                        ev.warning = lvl
                        if ev.first_warning_tick is None:
                            ev.first_warning_tick = tick
                    d = float(agent_dist[i])
                    smoke = d <= smoke_radius
                    aware = lvl > 0 or smoke or share_evac[i] > 0
                    if aware and ev.first_cue_tick is None:
                        ev.first_cue_tick = tick
                    ev.aware = ev.aware or aware
                    if decide_only_when_aware and not aware:
                        continue
                    ds, hard = ds_hards[i]
                    prem, prem_mit = prems[i]
                    batch_agents.append(a)
                    batch_idx.append(i)
                    batch_obs.append(
                        Observation(
                            agent_id=a.unique_id,
                            slot=a.slot,
                            kind=DecisionKind.EVENT,
                            year=y,
                            event_index=e,
                            tick=tick,
                            tick_minutes=tick_minutes,
                            profile=a.profile,
                            income=incomes[i],
                            ds_level=ds,
                            hardened=hard,
                            go_bag=a.go_bag,
                            insured=a.insured,
                            insurable=a.insurable,
                            prepared=ev.prepared,
                            defending=ev.defending,
                            location=a.location,
                            memory=mem_tuples[i],
                            weather=weather_name,
                            smoke_visible=smoke,
                            flames_visible=d <= flame_radius,
                            dist_to_fire=None if not np.isfinite(d) else d,
                            share_neighbors_evacuated=float(share_evac[i]),
                            warning=lvl,
                            policy=ctxs[i],
                            prices=_EMPTY,
                            premium=prem,
                            premium_if_mitigated=prem_mit,
                            lost_home_this_year=a.lost_home_this_year,
                        )
                    )
                    batch_masks.append(build_mask(DecisionKind.EVENT, a.mask_state(ds, hard)))
            actions = self._decide(batch_agents, batch_obs, batch_masks, event=e)
            for i, a, act in zip(batch_idx, batch_agents, actions, strict=True):
                ev = a.ev
                ev.last_action = act
                if act is Action.PREPARE:
                    ev.prepared = True
                elif act in EVACUATE_ACTIONS:
                    ev.departed = True
                    active_mask[i] = False
                    if ev.present:
                        departed_present[i] = 1.0
                        share_evac_dirty = True
                    ev.defending = ev.sheltering = False
                    ev.evac_action = act
                    ev.decision_tick = tick
                    delay = 0 if ev.prepared else ec.prep_delay_ticks
                    delay += ec.mobility_delay_ticks if a.attrs.mobility_limit else 0
                    delay += ec.no_vehicle_delay_ticks if not a.attrs.has_vehicle else 0
                    ev.departure_tick = tick + delay
                    pending.add(i)
                elif act is Action.DEFEND:
                    ev.defending = True
                elif act is Action.SHELTER_IN_PLACE:
                    ev.sheltering = True

            # active defence lowers spread into the defended structure
            for a in batch_agents:
                s = a.structure_id
                if a.ev.defending and s >= 0 and not defended_applied[s]:
                    state.receptivity[struct_cells[s, 0], struct_cells[s, 1]] *= (
                        cfg.fire.defend_factor
                    )
                    defended_applied[s] = True

            # departures onto the road
            burning_flat = burning.ravel()
            if pending:
                for i in sorted(pending):
                    a = agents[i]
                    if a.ev.departure_tick is not None and a.ev.departure_tick <= tick:
                        path = self._route(
                            a, int(start_node[i]), burning_flat, dist, tick, traffic, official_cache
                        )
                        traffic.add(i, path, tick)
                        a.ev.on_road = True
                        pending.discard(i)
                        if not path:
                            a.ev.entrapped = True
                            active_mask[i] = False
            stats = traffic.step(tick, burning_flat)
            for i in stats.exited:
                agents[i].ev.safe = True
                agents[i].ev.exit_tick = tick
            for i in stats.entrapped:
                agents[i].ev.entrapped = True
                active_mask[i] = False

            if not any_burning and not traffic.has_active and not pending:
                break

        return self._close_event(
            y, e, ign, state, agents, ws, traffic, min_dist, threat_tick, destroyed_before, t_end
        )

    def _route(
        self,
        a: Household,
        start: int,
        burning_flat: np.ndarray,
        dist: np.ndarray,
        tick: int,
        traffic: Traffic,
        official_cache: dict[int, list[int]],
    ) -> list[int]:
        official = a.ev.evac_action is Action.EVACUATE_OFFICIAL
        if official and start in official_cache and not burning_flat[start]:
            return list(official_cache[start])
        path = choose_route(
            self.land.roads, traffic, start, a.agent_type, official, burning_flat, dist, tick
        )
        if official and not burning_flat[start]:
            official_cache[start] = path
        return list(path)

    def _close_event(
        self,
        y: int,
        e: int,
        ign: tuple[int, int],
        state: Any,
        agents: list[Household],
        ws: WarningSystem,
        traffic: Traffic,
        min_dist: np.ndarray,
        threat_tick: np.ndarray,
        destroyed_before: np.ndarray,
        t_end: int,
    ) -> dict[str, Any]:
        cfg, L = self.cfg, self.land
        ad = cfg.adaptation
        burned = state.status != UNBURNED
        self.burn_year[burned] = y
        hit = burned[L.struct_rc[:, 0], L.struct_rc[:, 1]] & ~destroyed_before
        self.struct_destroyed |= hit
        self.ledger.destroyed += int(hit.sum())
        self._charge_event(agents, hit)
        # households hit
        for a in agents:
            if a.agent_type == "tourist":
                continue
            ev = a.ev
            lost = a.structure_id >= 0 and bool(hit[a.structure_id])
            if lost:
                a.lost_home_this_year = True
                a.remember(MemoryEntry(y, "lost_home"), ad.memory_len)
                a.attrs.risk_perception = 5.0
            if ev.warning > 0:
                a.remember(MemoryEntry(y, "warned", float(ev.warning)), ad.memory_len)
                a.attrs.risk_perception = min(5.0, a.attrs.risk_perception + ad.rp_bump_warned)
            if ev.departed:
                a.remember(MemoryEntry(y, "evacuated"), ad.memory_len)
            if ev.caught:
                a.remember(MemoryEntry(y, "caught"), ad.memory_len)
        for i, a in enumerate(agents):
            if a.agent_type != "tourist" and min_dist[i] <= ad.experience_radius:
                a.attrs.prior_fire_exp = True
                a.remember(MemoryEntry(y, "fire_nearby", float(min_dist[i])), ad.memory_len)
                a.attrs.risk_perception = min(5.0, a.attrs.risk_perception + ad.rp_bump_nearby)

        # ---- event row
        tm = self.tick_minutes
        exits = [v.exited_tick for v in traffic.vehicles if v.exited_tick is not None]
        clearance_tick = None
        if traffic.vehicles:
            clearance_tick = t_end if traffic.active else max(exits) if exits else t_end
        first = ws.first_issued_tick
        row: dict[str, Any] = {
            "year": y,
            "event": e,
            "ignition_r": ign[0],
            "ignition_c": ign[1],
            "wind_dir_deg": state.wind_dir_deg,
            "ticks": t_end,
            "fire_active_at_end": bool(state.active),
            "cells_burned": int(burned.sum()),
            "run_start_cells": self._run_start_cells,
            "run_cleared": self._run_cleared,
            "structures_destroyed": int(hit.sum()),
            "first_warning_tick": first,
            "clearance_minutes": (clearance_tick - first) * tm
            if (clearance_tick is not None and first is not None)
            else None,
            "clearance_p95_minutes": (
                (float(np.percentile(exits, 95)) - first) * tm
                if (exits and first is not None)
                else None
            ),
            "peak_queue": traffic.peak_queue,
            "vehicles": len(traffic.vehicles),
        }
        for t in ("homeowner", "renter", "second_home", "lodging"):
            row[f"destroyed_{t}"] = int((hit & (self.struct_tenure == t)).sum())
        for t in ("homeowner", "renter", "second_home", "tourist"):
            sub = [a for a in agents if a.agent_type == t and a.ev.present]
            row[f"present_{t}"] = len(sub)
            row[f"caught_{t}"] = sum(a.ev.caught for a in sub)
            row[f"entrapped_{t}"] = sum(a.ev.entrapped for a in sub)
            row[f"evacuated_{t}"] = sum(a.ev.departed for a in sub)
        self.recorder.events.append(row)

        for i, a in enumerate(agents):
            ev = a.ev
            self.recorder.agent_events.append(
                {
                    "year": y,
                    "event": e,
                    "slot": a.slot,
                    "agent_id": a.unique_id,
                    "agent_type": a.agent_type,
                    "persons": a.persons,
                    "income_band": a.attrs.income_band,
                    "worry_before": self._worry_before[i],
                    "present": ev.present,
                    "aware": ev.aware,
                    "warning": int(ev.warning),
                    "first_cue_tick": ev.first_cue_tick,
                    "first_warning_tick": ev.first_warning_tick,
                    "decision_tick": ev.decision_tick,
                    "departure_tick": ev.departure_tick if ev.on_road else None,
                    "exit_tick": ev.exit_tick,
                    "evac_action": str(ev.evac_action) if ev.evac_action else None,
                    "prepared": ev.prepared,
                    "defended": ev.defending,
                    "sheltered": ev.sheltering,
                    "caught": ev.caught,
                    "entrapped": ev.entrapped,
                    "structure_lost": bool(a.structure_id >= 0 and hit[a.structure_id]),
                    "min_dist_cells": float(min_dist[i]) if np.isfinite(min_dist[i]) else None,
                    "threat_tick": int(threat_tick[i]) if threat_tick[i] >= 0 else None,
                    "timely": bool(
                        threat_tick[i] >= 0
                        and ev.on_road
                        and ev.departure_tick is not None
                        and ev.departure_tick < threat_tick[i]
                    ),
                }
            )
        return row

    def _charge_event(self, agents: list[Household], hit: np.ndarray) -> None:
        """Reward charges of one event: uninsured loss, harm, evacuation, risk."""
        costs, rc = self.cfg.costs, self.cfg.reward
        cover = self.cfg.insurer.coverage
        self._event_costs = []
        for a in agents:
            ev = a.ev
            loss = 0.0
            if a.agent_type != "tourist" and a.structure_id >= 0 and bool(hit[a.structure_id]):
                value = (
                    costs.contents_value_renter
                    if a.agent_type == "renter"
                    else costs.structure_value
                )
                loss = value * (1.0 - cover * float(a.insured))
                self.reward.charge(a.unique_id, a.agent_type, loss, "structure")
            harm = rc.harm_per_person * a.persons if (ev.caught or ev.entrapped) else 0.0
            self.reward.charge(a.unique_id, a.agent_type, harm, "harm")
            evac = costs.evacuation_cost if ev.departed else 0.0
            self.reward.charge(a.unique_id, a.agent_type, evac, "evacuation")
            self.ledger.persons_harmed += a.persons if (ev.caught or ev.entrapped) else 0
            self.ledger.evacuations += int(ev.departed)
            self._event_costs.append(
                {
                    "slot": a.slot,
                    "agent_type": a.agent_type,
                    "persons": a.persons,
                    "present": ev.present,
                    "aware": ev.aware,
                    "structure": loss,
                    "harm": harm,
                    "evacuation": evac,
                }
            )
            penalty = self.reward.risk_penalty(loss + harm, self._income(a))
            self.reward.charge(a.unique_id, a.agent_type, penalty, "risk")

    # ============================================================ recording

    def _social_cost(self) -> dict[str, float]:
        """What the year cost everyone, whoever paid (M8's primary outcome).

        Unlike the reward (a household's private view), insured losses count in full,
        and premiums and subsidies do not count: they only move money around."""
        c, led = self.cfg.costs, self.ledger
        parts = {
            "social_structure": c.structure_value * led.destroyed,
            "social_harm": self.cfg.reward.harm_per_person * led.persons_harmed,
            "social_mitigation": led.private_spend + led.public_spend,
            "social_evacuation": c.evacuation_cost * led.evacuations,
            "social_move": led.move_cost,
        }
        return {**parts, "social_cost": float(sum(parts.values()))}

    def _record_year(self, y: int) -> None:
        res = list(self.residents.values())
        ds = self.struct_ds
        ten = self.struct_tenure
        resid = ten != "lodging"
        row: dict[str, Any] = {
            "year": y,
            "events": self.ledger.events,
            "structures_destroyed": self.ledger.destroyed,
            "ds_any_share": float((ds[resid] >= 1).mean()) if resid.any() else 0.0,
            "ds_full_share": float((ds[resid] >= 2).mean()) if resid.any() else 0.0,
            "hardened_share": float(self.struct_hardened[resid].mean()) if resid.any() else 0.0,
        }
        for t in RESIDENT_TYPES:
            m = ten == t
            row[f"n_struct_{t}"] = int(m.sum())
            row[f"ds_any_share_{t}"] = float((ds[m] >= 1).mean()) if m.any() else 0.0
            sub = [a for a in res if a.agent_type == t]
            row[f"insured_share_{t}"] = float(np.mean([a.insured for a in sub])) if sub else 0.0
        low = [
            a.structure_id
            for a in res
            if a.agent_type in ("homeowner", "second_home") and a.attrs.income_band <= 2
        ]
        row["ds_any_share_low_income"] = float((ds[low] >= 1).mean()) if low else 0.0
        ins = [
            a.structure_id
            for a in res
            if a.agent_type in ("homeowner", "second_home") and a.insured
        ]
        row["ds_any_share_insured_owner"] = float((ds[ins] >= 1).mean()) if ins else None
        rent = ten == "renter"
        row["ds_any_share_rental"] = float((ds[rent] >= 1).mean()) if rent.any() else 0.0
        renters = [a for a in res if a.agent_type == "renter"]
        row["go_bag_share_renter"] = float(np.mean([a.go_bag for a in renters])) if renters else 0.0
        row["n_tourist_groups"] = len(self.tourists)
        row["n_households"] = len(res)
        for k, v in vars(self.ledger).items():
            if k not in ("events", "destroyed"):
                row[k] = v
        row.update(self.reward.close_year())
        row.update(self._social_cost())
        self.recorder.yearly.append(row)
        if self.cfg.output.agent_snapshots:
            for a in res:
                snap = a.snapshot()
                snap["year"] = y
                snap["ds_level"] = int(ds[a.structure_id])
                snap["hardened"] = bool(self.struct_hardened[a.structure_id])
                self.recorder.agents.append(snap)
