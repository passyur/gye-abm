"""RL renderer: an :class:`Observation` -> one fixed-length float vector, plus
the action mask over every :class:`Action`.

One vector layout serves every decision kind (a one-hot says which), so one
policy per agent type can make all of that type's decisions. Inputs are scaled
by hand to roughly [0, 1] or [-1, 1]; nothing is fitted, so there is no
normalizer to save.

Perception is the same as the LLM prompt's: the distance to the fire is only
known while smoke is visible, otherwise the feature reads "far" (1.0).

Policy inputs (``pol_*``) are shown only where the policy can change that agent's
own costs or options (:func:`visible_policies`): a tourist never sees a building
code, and nobody sees a subsidy or a premium in the middle of a fire. Version 1 showed every
policy to everyone, and two of three human-like policies learned to evacuate
tourists later when a code was in force.

Any change here is a change to the experiment: bump :data:`RL_RENDERER_VERSION`.
Trained policies record the version and fingerprint and are always fed the
encoding they were trained on, so version 1 policies still run as they did.
"""

from __future__ import annotations

import functools
import hashlib
from collections.abc import Sequence

import numpy as np

from gye_abm.agents.actions import Action, ActionMask, DecisionKind, WarningLevel
from gye_abm.agents.observation import Observation

RL_RENDERER_V1 = "rl-features-v1"  # every policy input visible to every agent
RL_RENDERER_VERSION = "rl-features-v2"  # same layout; policy inputs gated
RL_RENDERER_VERSIONS = (RL_RENDERER_V1, RL_RENDERER_VERSION)

ACTIONS: tuple[Action, ...] = tuple(Action)
ACTION_INDEX = {a: i for i, a in enumerate(ACTIONS)}
N_ACTIONS = len(ACTIONS)
IDLE_ACTION = ACTION_INDEX[Action.NONE]

KINDS = (DecisionKind.MITIGATION, DecisionKind.INSURANCE, DecisionKind.TENURE, DecisionKind.EVENT)
TYPES = ("homeowner", "renter", "second_home", "tourist")
WEATHERS = ("normal", "dry", "extreme")
PRICED = (Action.DS_BASIC, Action.DS_FULL, Action.HARDEN, Action.GO_BAG)
_PRICED_KEYS = tuple(str(a) for a in PRICED)
_KIND_COL = {k: i for i, k in enumerate(KINDS)}
_TYPE_COL = {t: 4 + i for i, t in enumerate(TYPES)}
_WEATHER_COL = {w: 45 + i for i, w in enumerate(WEATHERS)}
DIST_SCALE_CELLS = 30.0
POLICY_FEATURES = (
    "pol_subsidy",
    "pol_insurance_discount",
    "pol_code_p",
    "pol_landlord_req",
    "pol_tourist_alerts",
)

RL_FEATURES: tuple[str, ...] = (
    *(f"kind_{k}" for k in KINDS),
    *(f"type_{t}" for t in TYPES),
    "income",
    "persons",
    "years_in_area",
    "prior_fire_exp",
    "rp_c",
    "mobility_limit",
    "has_vehicle",
    "lease_years",
    "share_present",
    "property_manager",
    "familiarity",
    "camp",
    "ds_level",
    "hardened",
    "go_bag",
    "insured",
    "insurable",
    "prepared",
    "defending",
    "lost_home_this_year",
    *(f"price_{a}" for a in PRICED),
    "premium",
    "premium_saving",
    "mem_fire_nearby",
    "mem_warned",
    "mem_evacuated",
    "mem_caught",
    "mem_lost_home",
    "years_since_fire",
    *POLICY_FEATURES,
    *(f"weather_{w}" for w in WEATHERS),
    "event_hours",
    "warn_ready",
    "warn_set",
    "warn_go",
    "smoke",
    "flames",
    "fire_dist",
    "neighbors_evacuated",
    "neighbors_mitigated",
)
N_FEATURES = len(RL_FEATURES)


def rl_fingerprint(version: str = RL_RENDERER_VERSION) -> str:
    text = "|".join([version, *RL_FEATURES, "#", *ACTIONS])
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def visible_policies(agent_type: str, kind: DecisionKind) -> frozenset[str]:
    """Policy inputs that can change this agent's own costs or options at this decision.

    During a fire no mitigation or insurance policy does: what they changed (defensible
    space, insurance) is already in the agent's own state. Renters don't see the code,
    which skips rentals by default (``policy.code.applies_to_rentals``).
    """
    if agent_type == "tourist":
        return frozenset({"pol_tourist_alerts"})
    if kind is DecisionKind.EVENT:
        return frozenset()
    if agent_type == "renter":
        return frozenset({"pol_landlord_req"})
    return frozenset({"pol_subsidy", "pol_insurance_discount", "pol_code_p"})


def _fill_rl_row(out: np.ndarray, row: int, o: Observation, gated: bool) -> None:
    """Write one observation into ``out[row]``. Columns are hard-coded in
    :data:`RL_FEATURES` order and the gating repeats :func:`visible_policies`;
    tests/test_rl.py checks this against the original encoder, so update both."""
    p = o.profile
    kind = o.kind
    out[row, _KIND_COL[kind]] = 1.0
    at = p.agent_type
    tcol = _TYPE_COL.get(at)
    if tcol is not None:
        out[row, tcol] = 1.0

    inc_raw = o.income
    income = inc_raw if inc_raw > 1.0 else 1.0
    x = inc_raw / 100_000.0
    out[row, 8] = 0.0 if x < 0.0 else (3.0 if x > 3.0 else x)
    x = (p.group_size or p.hh_size) / 5.0
    out[row, 9] = 0.0 if x < 0.0 else (2.0 if x > 2.0 else x)
    x = p.years_in_area / 20.0
    out[row, 10] = 0.0 if x < 0.0 else (2.0 if x > 2.0 else x)
    if p.prior_fire_exp:
        out[row, 11] = 1.0
    out[row, 12] = (p.risk_perception - 3.0) / 2.0
    if p.mobility_limit:
        out[row, 13] = 1.0
    if p.has_vehicle:
        out[row, 14] = 1.0
    if p.lease_years:
        x = p.lease_years / 5.0
        out[row, 15] = 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)
    if p.share_present:
        out[row, 16] = p.share_present
    if p.property_manager:
        out[row, 17] = 1.0
    if p.familiarity:
        out[row, 18] = p.familiarity / 5.0
    if p.lodging_type == "camp":
        out[row, 19] = 1.0

    out[row, 20] = o.ds_level / 2.0
    if o.hardened:
        out[row, 21] = 1.0
    if o.go_bag:
        out[row, 22] = 1.0
    if o.insured:
        out[row, 23] = 1.0
    if o.insurable:
        out[row, 24] = 1.0
    if o.prepared:
        out[row, 25] = 1.0
    if o.defending:
        out[row, 26] = 1.0
    if o.lost_home_this_year:
        out[row, 27] = 1.0

    prices = o.prices
    if prices:
        for k_i, pkey in enumerate(_PRICED_KEYS):
            val = prices.get(pkey, 0.0)
            if val:
                x = val / income
                out[row, 28 + k_i] = 0.0 if x < 0.0 else (2.0 if x > 2.0 else x)

    if not (gated and kind is DecisionKind.EVENT):
        premium = o.premium
        saving = premium - o.premium_if_mitigated
        if premium:
            x = 10.0 * premium / income
            out[row, 32] = 0.0 if x < 0.0 else (3.0 if x > 3.0 else x)
        if saving:
            x = 10.0 * saving / income
            out[row, 33] = -1.0 if x < -1.0 else (1.0 if x > 1.0 else x)

    mem = o.memory
    if mem:
        n_fire = n_warn = n_evac = 0
        caught = lost = False
        max_fire = -1_000_000_000
        for m in mem:
            mk = m.kind
            if mk == "fire_nearby":
                n_fire += 1
                if m.year > max_fire:
                    max_fire = m.year
            elif mk == "warned":
                n_warn += 1
            elif mk == "evacuated":
                n_evac += 1
            elif mk == "caught":
                caught = True
            elif mk == "lost_home":
                lost = True
        if n_fire:
            x = n_fire / 3.0
            out[row, 34] = 2.0 if x > 2.0 else x
            x = (o.year - max_fire) / 10.0
            out[row, 39] = 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)
        else:
            out[row, 39] = 1.0
        if n_warn:
            x = n_warn / 3.0
            out[row, 35] = 2.0 if x > 2.0 else x
        if n_evac:
            x = n_evac / 3.0
            out[row, 36] = 2.0 if x > 2.0 else x
        if caught:
            out[row, 37] = 1.0
        if lost:
            out[row, 38] = 1.0
    else:
        out[row, 39] = 1.0

    pol = o.policy
    if pol is not None:
        if not gated:
            out[row, 40] = pol.subsidy_share * pol.subsidy_eligible
            out[row, 41] = pol.insurance_discount
            out[row, 42] = pol.code_enforcement_p
            out[row, 43] = pol.landlord_requirement_share
            if pol.tourist_alerts:
                out[row, 44] = 1.0
        elif at == "tourist":
            if pol.tourist_alerts:
                out[row, 44] = 1.0
        elif kind is not DecisionKind.EVENT:
            if at == "renter":
                out[row, 43] = pol.landlord_requirement_share
            else:
                out[row, 40] = pol.subsidy_share * pol.subsidy_eligible
                out[row, 41] = pol.insurance_discount
                out[row, 42] = pol.code_enforcement_p

    wcol = _WEATHER_COL.get(o.weather)
    if wcol is not None:
        out[row, wcol] = 1.0

    tick = o.tick
    if tick:
        x = (tick * o.tick_minutes / 60.0) / 6.0
        out[row, 48] = 0.0 if x < 0.0 else (2.0 if x > 2.0 else x)

    warn = o.warning
    if warn >= WarningLevel.READY:
        out[row, 49] = 1.0
        if warn >= WarningLevel.SET:
            out[row, 50] = 1.0
            if warn >= WarningLevel.GO:
                out[row, 51] = 1.0
    if o.smoke_visible:
        out[row, 52] = 1.0
        d = o.dist_to_fire
        if d is not None:
            x = d / DIST_SCALE_CELLS
            out[row, 54] = 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)
        else:
            out[row, 54] = 1.0
    else:
        out[row, 54] = 1.0
    if o.flames_visible:
        out[row, 53] = 1.0
    if o.share_neighbors_evacuated:
        out[row, 55] = o.share_neighbors_evacuated
    if o.share_neighbors_mitigated:
        out[row, 56] = o.share_neighbors_mitigated


def rl_obs_batch(obs: Sequence[Observation], version: str = RL_RENDERER_VERSION) -> np.ndarray:
    """Render a batch of observations directly into an (n, N_FEATURES) float32 array."""
    if version not in RL_RENDERER_VERSIONS:
        raise ValueError(f"unknown RL renderer {version!r}; known: {RL_RENDERER_VERSIONS}")
    n = len(obs)
    out = np.zeros((n, N_FEATURES), dtype=np.float32)
    gated = version != RL_RENDERER_V1
    for i, o in enumerate(obs):
        _fill_rl_row(out, i, o, gated)
    return out


def rl_obs(o: Observation, version: str = RL_RENDERER_VERSION) -> np.ndarray:
    if version not in RL_RENDERER_VERSIONS:
        raise ValueError(f"unknown RL renderer {version!r}; known: {RL_RENDERER_VERSIONS}")
    out = np.zeros((1, N_FEATURES), dtype=np.float32)
    _fill_rl_row(out, 0, o, version != RL_RENDERER_V1)
    return out[0]


@functools.lru_cache(maxsize=256)
def _mask_vector_cached(mask: ActionMask) -> np.ndarray:
    m = np.zeros(N_ACTIONS, np.int8)
    for a in mask.allowed:
        m[ACTION_INDEX[a]] = 1
    m.flags.writeable = False
    return m


def mask_vector(mask: ActionMask) -> np.ndarray:
    """Allowed actions as an int8 vector over :data:`ACTIONS`."""
    return _mask_vector_cached(mask)


_IDLE_MASK = np.zeros(N_ACTIONS, np.int8)
_IDLE_MASK[IDLE_ACTION] = 1
_IDLE_MASK.flags.writeable = False


def idle_mask() -> np.ndarray:
    """Mask for an agent with nothing to decide at this step (only the no-op)."""
    return _IDLE_MASK.copy()
