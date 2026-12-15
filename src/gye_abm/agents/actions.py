"""Actions, decision kinds and action masks.

Who *can* act is as important as preference, so availability is explicit: every
decision is made against an :class:`ActionMask` built here from the agent's type
and state, and the model rejects any decision outside the mask.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from enum import IntEnum, StrEnum

import numpy as np


class DecisionKind(StrEnum):
    MITIGATION = "mitigation"
    INSURANCE = "insurance"
    TENURE = "tenure"
    EVENT = "event"


class Action(StrEnum):
    # yearly: mitigation (second-home owners hire these remotely)
    NO_ACTION = "no_action"
    DS_BASIC = "ds_basic"
    DS_FULL = "ds_full"
    HARDEN = "harden"
    GO_BAG = "go_bag"
    ASK_LANDLORD = "ask_landlord"
    # yearly: insurance
    INSURE = "insure"
    NO_INSURE = "no_insure"
    # yearly: tenure
    STAY = "stay"
    MOVE = "move"
    # event
    PREPARE = "prepare"
    EVACUATE_OFFICIAL = "evacuate_official"
    EVACUATE_OWN = "evacuate_own"
    WAIT_AND_SEE = "wait_and_see"
    DEFEND = "defend"
    SHELTER_IN_PLACE = "shelter_in_place"
    LEAVE_EARLY = "leave_early"
    NONE = "none"  # absent second-home owner, or already gone


EVACUATE_ACTIONS = frozenset({Action.EVACUATE_OFFICIAL, Action.EVACUATE_OWN, Action.LEAVE_EARLY})

ACTIONS_BY_KIND: dict[DecisionKind, tuple[Action, ...]] = {
    DecisionKind.MITIGATION: (
        Action.NO_ACTION,
        Action.DS_BASIC,
        Action.DS_FULL,
        Action.HARDEN,
        Action.GO_BAG,
        Action.ASK_LANDLORD,
    ),
    DecisionKind.INSURANCE: (Action.INSURE, Action.NO_INSURE),
    DecisionKind.TENURE: (Action.STAY, Action.MOVE),
    DecisionKind.EVENT: (
        Action.PREPARE,
        Action.EVACUATE_OFFICIAL,
        Action.EVACUATE_OWN,
        Action.WAIT_AND_SEE,
        Action.DEFEND,
        Action.SHELTER_IN_PLACE,
        Action.LEAVE_EARLY,
        Action.NONE,
    ),
}

KINDS_BY_TYPE: dict[str, tuple[DecisionKind, ...]] = {
    "homeowner": (
        DecisionKind.MITIGATION,
        DecisionKind.INSURANCE,
        DecisionKind.TENURE,
        DecisionKind.EVENT,
    ),
    "renter": (
        DecisionKind.MITIGATION,
        DecisionKind.INSURANCE,
        DecisionKind.TENURE,
        DecisionKind.EVENT,
    ),
    "second_home": (DecisionKind.MITIGATION, DecisionKind.INSURANCE, DecisionKind.EVENT),
    "tourist": (DecisionKind.EVENT,),
}


class WarningLevel(IntEnum):
    NONE = 0
    READY = 1
    SET = 2
    GO = 3


DS_LEVELS = ("none", "basic", "full")


@dataclass(frozen=True, slots=True)
class MaskState:
    """The slice of agent state that decides which actions are legal."""

    agent_type: str
    ds_level: int = 0  # of the structure the agent lives in (0 none, 1 basic, 2 full)
    hardened: bool = False
    go_bag: bool = False
    asked_landlord: bool = False
    insurable: bool = True
    present: bool = True
    departed: bool = False
    caught: bool = False
    prepared: bool = False
    warning: WarningLevel = WarningLevel.NONE


@dataclass(frozen=True, slots=True)
class ActionMask:
    kind: DecisionKind
    allowed: tuple[Action, ...]

    def __post_init__(self) -> None:
        if not self.allowed:
            raise ValueError("an action mask must allow at least one action")
        legal = set(ACTIONS_BY_KIND[self.kind])
        bad = [a for a in self.allowed if a not in legal]
        if bad:
            raise ValueError(f"{bad} are not {self.kind} actions")

    def __contains__(self, a: object) -> bool:
        return a in self.allowed

    def __len__(self) -> int:
        return len(self.allowed)

    def as_bool(self) -> np.ndarray:
        """Boolean vector over ``ACTIONS_BY_KIND[kind]`` (for RL / feature renderers)."""
        return np.array([a in self.allowed for a in ACTIONS_BY_KIND[self.kind]])


@functools.lru_cache(maxsize=512)
def build_mask(kind: DecisionKind, s: MaskState) -> ActionMask:
    t = s.agent_type
    if kind not in KINDS_BY_TYPE[t]:
        raise ValueError(f"{t} agents make no {kind} decisions")

    if kind is DecisionKind.MITIGATION:
        allowed = [Action.NO_ACTION]
        if t in ("homeowner", "second_home"):
            if s.ds_level < 1:
                allowed.append(Action.DS_BASIC)
            if s.ds_level < 2:
                allowed.append(Action.DS_FULL)
            if not s.hardened:
                allowed.append(Action.HARDEN)
            if t == "homeowner" and not s.go_bag:
                allowed.append(Action.GO_BAG)
        elif t == "renter":
            if not s.go_bag:
                allowed.append(Action.GO_BAG)
            if s.ds_level < 1 and not s.asked_landlord:
                allowed.append(Action.ASK_LANDLORD)
        return ActionMask(kind, tuple(allowed))

    if kind is DecisionKind.INSURANCE:
        allowed = [Action.INSURE, Action.NO_INSURE] if s.insurable else [Action.NO_INSURE]
        return ActionMask(kind, tuple(allowed))

    if kind is DecisionKind.TENURE:
        return ActionMask(kind, (Action.STAY, Action.MOVE))

    # EVENT
    if not s.present or s.departed or s.caught:
        return ActionMask(kind, (Action.NONE,))
    knows_official = s.warning >= WarningLevel.READY
    if t == "tourist":
        allowed = [Action.EVACUATE_OWN, Action.WAIT_AND_SEE]
        if knows_official:
            allowed.insert(0, Action.EVACUATE_OFFICIAL)
        if s.warning < WarningLevel.GO:
            allowed.append(Action.LEAVE_EARLY)
        return ActionMask(kind, tuple(allowed))
    allowed = []
    if not s.prepared:
        allowed.append(Action.PREPARE)
    if knows_official:
        allowed.append(Action.EVACUATE_OFFICIAL)
    allowed += [Action.EVACUATE_OWN, Action.WAIT_AND_SEE]
    if t in ("homeowner", "second_home"):
        allowed.append(Action.DEFEND)
    allowed.append(Action.SHELTER_IN_PLACE)
    return ActionMask(kind, tuple(allowed))
