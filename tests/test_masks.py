"""Property tests: masks forbid illegal actions, and backends respect masks."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from gye_abm.agents.actions import (
    ACTIONS_BY_KIND,
    KINDS_BY_TYPE,
    Action,
    DecisionKind,
    MaskState,
    WarningLevel,
    build_mask,
)
from gye_abm.agents.observation import Observation, PolicyContext, Profile
from gye_abm.backends import RandomBackend, RuleBackend
from gye_abm.config import Config

TYPES = ["homeowner", "renter", "second_home", "tourist"]

mask_states = st.builds(
    MaskState,
    agent_type=st.sampled_from(TYPES),
    ds_level=st.integers(0, 2),
    hardened=st.booleans(),
    go_bag=st.booleans(),
    asked_landlord=st.booleans(),
    insurable=st.booleans(),
    present=st.booleans(),
    departed=st.booleans(),
    caught=st.booleans(),
    prepared=st.booleans(),
    warning=st.sampled_from(list(WarningLevel)),
)


def _illegal(kind: DecisionKind, s: MaskState) -> set[Action]:
    """Independent statement of the rules, written from the spec's agent table."""
    bad: set[Action] = set()
    t = s.agent_type
    if kind is DecisionKind.MITIGATION:
        if t != "renter":
            bad.add(Action.ASK_LANDLORD)
        if t not in ("renter", "homeowner") or s.go_bag:
            bad.add(Action.GO_BAG)
        if t == "renter":
            bad |= {Action.DS_BASIC, Action.DS_FULL, Action.HARDEN}
            if s.go_bag:
                bad.add(Action.GO_BAG)
            if s.ds_level >= 1 or s.asked_landlord:
                bad.add(Action.ASK_LANDLORD)
        if s.ds_level >= 1:
            bad.add(Action.DS_BASIC)
        if s.ds_level >= 2:
            bad.add(Action.DS_FULL)
        if s.hardened:
            bad.add(Action.HARDEN)
    elif kind is DecisionKind.INSURANCE:
        if not s.insurable:
            bad.add(Action.INSURE)
    elif kind is DecisionKind.EVENT:
        everything = set(ACTIONS_BY_KIND[kind])
        if not s.present or s.departed or s.caught:
            return everything - {Action.NONE}
        bad.add(Action.NONE)
        if t in ("renter", "tourist"):
            bad.add(Action.DEFEND)
        if t == "tourist":
            bad |= {Action.PREPARE, Action.SHELTER_IN_PLACE}
        else:
            bad.add(Action.LEAVE_EARLY)
        if s.prepared:
            bad.add(Action.PREPARE)
        if s.warning < WarningLevel.READY:
            bad.add(Action.EVACUATE_OFFICIAL)
        if s.warning >= WarningLevel.GO:
            bad.add(Action.LEAVE_EARLY)
    return bad


@given(mask_states, st.sampled_from(list(DecisionKind)))
@settings(max_examples=500)
def test_masks_forbid_illegal_actions(s: MaskState, kind: DecisionKind) -> None:
    if kind not in KINDS_BY_TYPE[s.agent_type]:
        with pytest.raises(ValueError):
            build_mask(kind, s)
        return
    m = build_mask(kind, s)
    assert len(m) >= 1
    assert not (set(m.allowed) & _illegal(kind, s))
    assert set(m.allowed) <= set(ACTIONS_BY_KIND[kind])
    assert len(set(m.allowed)) == len(m.allowed)
    assert m.as_bool().sum() == len(m)


def test_who_can_act_differs_by_type() -> None:
    ev = DecisionKind.EVENT
    assert Action.DEFEND in build_mask(ev, MaskState("homeowner"))
    assert Action.DEFEND not in build_mask(ev, MaskState("renter"))
    assert Action.HARDEN in build_mask(DecisionKind.MITIGATION, MaskState("homeowner"))
    assert Action.HARDEN not in build_mask(DecisionKind.MITIGATION, MaskState("renter"))
    assert build_mask(ev, MaskState("second_home", present=False)).allowed == (Action.NONE,)
    assert KINDS_BY_TYPE["tourist"] == (DecisionKind.EVENT,)


profiles = st.builds(
    Profile,
    agent_type=st.sampled_from(TYPES),
    years_in_area=st.floats(0, 50),
    prior_fire_exp=st.booleans(),
    income_band=st.integers(1, 5),
    hh_size=st.integers(1, 5),
    mobility_limit=st.booleans(),
    risk_perception=st.floats(1, 5),
    has_vehicle=st.booleans(),
    structure_id=st.integers(-1, 100),
    familiarity=st.one_of(st.none(), st.integers(1, 5)),
)

CTX = PolicyContext("baseline", 0.0, False, "none", 0.0, 0.0, 0.0, False)


@given(
    profiles,
    mask_states,
    st.sampled_from(list(DecisionKind)),
    st.booleans(),
    st.booleans(),
    st.one_of(st.none(), st.floats(0, 100)),
    st.floats(0, 1),
    st.integers(0, 2**31),
)
@settings(max_examples=400)
def test_backends_always_choose_inside_mask(  # type: ignore[no-untyped-def]
    prof, ms, kind, smoke, flames, dist, share, seed
) -> None:
    ms = MaskState(
        **{**{f: getattr(ms, f) for f in ms.__dataclass_fields__}, "agent_type": prof.agent_type}
    )
    if kind not in KINDS_BY_TYPE[prof.agent_type]:
        return
    mask = build_mask(kind, ms)
    obs = Observation(
        agent_id=1,
        slot=1,
        kind=kind,
        year=0,
        event_index=0,
        tick=1,
        tick_minutes=5.0,
        profile=prof,
        income=50_000.0,
        ds_level=ms.ds_level,
        hardened=ms.hardened,
        go_bag=ms.go_bag,
        insured=True,
        insurable=ms.insurable,
        prepared=ms.prepared,
        defending=False,
        location=(0, 0),
        memory=(),
        weather="dry",
        smoke_visible=smoke,
        flames_visible=flames,
        dist_to_fire=dist,
        share_neighbors_evacuated=share,
        warning=ms.warning,
        policy=CTX,
        prices={"ds_basic": 3000.0, "ds_full": 10000.0, "harden": 25000.0, "go_bag": 150.0},
        premium=2000.0,
        premium_if_mitigated=1500.0,
    )
    cfg = Config()
    for be in (RuleBackend(cfg.backend.rules, cfg.event.smoke_radius), RandomBackend()):
        d = be.decide(obs, mask, np.random.default_rng(seed))
        assert d.action in mask, (be.name, d.action, mask.allowed)
