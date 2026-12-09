"""RL renderer: an :class:`Observation` -> one fixed-length float vector, plus
the action mask over every :class:`Action`.

One vector layout serves every decision kind (a one-hot says which), so one
policy per agent type can make all of that type's decisions. Inputs are scaled
by hand to roughly [0, 1] or [-1, 1]; nothing is fitted, so there is no
normalizer to save.

Perception is the same as the LLM prompt's: the distance to the fire is only
known while smoke is visible, otherwise the feature reads "far" (1.0).

Any change here is a change to the experiment: bump :data:`RL_RENDERER_VERSION`.
Trained policies record the fingerprint and refuse to load under another one.
"""

from __future__ import annotations

import hashlib

import numpy as np

from gye_abm.agents.actions import Action, ActionMask, DecisionKind, WarningLevel
from gye_abm.agents.observation import Observation

RL_RENDERER_VERSION = "rl-features-v1"

ACTIONS: tuple[Action, ...] = tuple(Action)
ACTION_INDEX = {a: i for i, a in enumerate(ACTIONS)}
N_ACTIONS = len(ACTIONS)
IDLE_ACTION = ACTION_INDEX[Action.NONE]

KINDS = (DecisionKind.MITIGATION, DecisionKind.INSURANCE, DecisionKind.TENURE, DecisionKind.EVENT)
TYPES = ("homeowner", "renter", "second_home", "tourist")
WEATHERS = ("normal", "dry", "extreme")
PRICED = (Action.DS_BASIC, Action.DS_FULL, Action.HARDEN, Action.GO_BAG)
DIST_SCALE_CELLS = 30.0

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
    "pol_subsidy",
    "pol_insurance_discount",
    "pol_code_p",
    "pol_landlord_req",
    "pol_tourist_alerts",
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


def rl_fingerprint() -> str:
    text = "|".join([RL_RENDERER_VERSION, *RL_FEATURES, "#", *ACTIONS])
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(min(max(x, lo), hi))


def rl_obs(o: Observation) -> np.ndarray:
    p = o.profile
    income = max(o.income, 1.0)
    mem = o.memory
    count = {k: sum(1 for m in mem if m.kind == k) for k in ("fire_nearby", "warned", "evacuated")}
    fires = [m.year for m in mem if m.kind == "fire_nearby"]
    pol = o.policy
    d = o.dist_to_fire
    fire_dist = _clip(d / DIST_SCALE_CELLS) if (o.smoke_visible and d is not None) else 1.0
    hours = (o.tick or 0) * o.tick_minutes / 60.0
    v = [
        *(float(o.kind is k) for k in KINDS),
        *(float(p.agent_type == t) for t in TYPES),
        _clip(o.income / 100_000.0, 0.0, 3.0),
        _clip((p.group_size or p.hh_size) / 5.0, 0.0, 2.0),
        _clip(p.years_in_area / 20.0, 0.0, 2.0),
        float(p.prior_fire_exp),
        (p.risk_perception - 3.0) / 2.0,
        float(p.mobility_limit),
        float(p.has_vehicle),
        _clip((p.lease_years or 0.0) / 5.0),
        float(p.share_present or 0.0),
        float(bool(p.property_manager)),
        (p.familiarity or 0) / 5.0,
        float(p.lodging_type == "camp"),
        o.ds_level / 2.0,
        float(o.hardened),
        float(o.go_bag),
        float(o.insured),
        float(o.insurable),
        float(o.prepared),
        float(o.defending),
        float(o.lost_home_this_year),
        *(_clip(o.prices.get(str(a), 0.0) / income, 0.0, 2.0) for a in PRICED),
        _clip(10.0 * o.premium / income, 0.0, 3.0),
        _clip(10.0 * (o.premium - o.premium_if_mitigated) / income, -1.0, 1.0),
        _clip(count["fire_nearby"] / 3.0, 0.0, 2.0),
        _clip(count["warned"] / 3.0, 0.0, 2.0),
        _clip(count["evacuated"] / 3.0, 0.0, 2.0),
        float(any(m.kind == "caught" for m in mem)),
        float(any(m.kind == "lost_home" for m in mem)),
        _clip((o.year - max(fires)) / 10.0) if fires else 1.0,
        (pol.subsidy_share * pol.subsidy_eligible) if pol else 0.0,
        pol.insurance_discount if pol else 0.0,
        pol.code_enforcement_p if pol else 0.0,
        pol.landlord_requirement_share if pol else 0.0,
        float(pol.tourist_alerts) if pol else 0.0,
        *(float(o.weather == w) for w in WEATHERS),
        _clip(hours / 6.0, 0.0, 2.0),
        float(o.warning >= WarningLevel.READY),
        float(o.warning >= WarningLevel.SET),
        float(o.warning >= WarningLevel.GO),
        float(o.smoke_visible),
        float(o.flames_visible),
        fire_dist,
        float(o.share_neighbors_evacuated),
        float(o.share_neighbors_mitigated),
    ]
    return np.asarray(v, dtype=np.float32)


def mask_vector(mask: ActionMask) -> np.ndarray:
    """Allowed actions as an int8 vector over :data:`ACTIONS`."""
    m = np.zeros(N_ACTIONS, np.int8)
    for a in mask.allowed:
        m[ACTION_INDEX[a]] = 1
    return m


def idle_mask() -> np.ndarray:
    """Mask for an agent with nothing to decide at this step (only the no-op)."""
    m = np.zeros(N_ACTIONS, np.int8)
    m[IDLE_ACTION] = 1
    return m
