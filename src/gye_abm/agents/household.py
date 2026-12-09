"""Household agents. One base class; types differ in attributes and in the
actions their masks allow (see :mod:`gye_abm.agents.actions`)."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, ClassVar

import mesa

from gye_abm.agents.actions import Action, MaskState, WarningLevel
from gye_abm.agents.observation import MemoryEntry, Profile

if TYPE_CHECKING:
    import numpy as np


@dataclass
class Attrs:
    years_in_area: float
    prior_fire_exp: bool
    income_band: int
    hh_size: int
    mobility_limit: bool
    risk_perception: float
    has_vehicle: bool
    lease_years: float | None = None
    seasonal: bool | None = None
    share_present: float | None = None
    property_manager: bool | None = None
    stay_days: float | None = None
    familiarity: int | None = None
    lodging_type: str | None = None
    group_size: int | None = None


@dataclass
class EventState:
    present: bool = True
    aware: bool = False
    warning: WarningLevel = WarningLevel.NONE
    prepared: bool = False
    defending: bool = False
    sheltering: bool = False
    departed: bool = False  # chose to leave (may still be packing)
    on_road: bool = False
    safe: bool = False
    caught: bool = False  # still in place when the fire arrived
    entrapped: bool = False  # caught by fire on the road
    first_cue_tick: int | None = None
    first_warning_tick: int | None = None
    decision_tick: int | None = None
    departure_tick: int | None = None
    exit_tick: int | None = None
    evac_action: Action | None = None
    last_action: Action | None = None


class Household(mesa.Agent):
    agent_type: ClassVar[str] = "household"

    def __init__(
        self,
        model: mesa.Model,
        *,
        slot: int,
        attrs: Attrs,
        location: tuple[int, int],
        structure_id: int,
        landlord_id: int | None = None,
        insured: bool = False,
        year_joined: int = 0,
    ) -> None:
        super().__init__(model)
        self.slot = slot
        self.attrs = attrs
        self.location = location
        self.structure_id = structure_id
        self.landlord_id = landlord_id
        self.baseline_rp = attrs.risk_perception
        self.insured = insured
        self.insurable = True
        self.go_bag = False
        self.asked_landlord = False
        self.lost_home_this_year = False
        self.year_joined = year_joined
        self.memory: list[MemoryEntry] = []
        self.ev = EventState()
        self.decision_rng: np.random.Generator | None = None
        self.profile = self.make_profile()

    # ------------------------------------------------------------------ helpers

    def make_profile(self) -> Profile:
        a = self.attrs
        return Profile(
            agent_type=self.agent_type,
            years_in_area=a.years_in_area,
            prior_fire_exp=a.prior_fire_exp,
            income_band=a.income_band,
            hh_size=a.hh_size,
            mobility_limit=a.mobility_limit,
            risk_perception=round(a.risk_perception, 3),
            has_vehicle=a.has_vehicle,
            structure_id=self.structure_id,
            lease_years=a.lease_years,
            landlord_id=self.landlord_id,
            seasonal=a.seasonal,
            share_present=a.share_present,
            property_manager=a.property_manager,
            stay_days=a.stay_days,
            familiarity=a.familiarity,
            lodging_type=a.lodging_type,
            group_size=a.group_size,
        )

    @property
    def persons(self) -> int:
        return int(self.attrs.group_size or self.attrs.hh_size)

    def remember(self, entry: MemoryEntry, max_len: int) -> None:
        self.memory.append(entry)
        if len(self.memory) > max_len:
            del self.memory[: len(self.memory) - max_len]

    def reset_event(self, present: bool) -> None:
        self.ev = EventState(present=present)

    def mask_state(self, ds_level: int, hardened: bool) -> MaskState:
        return MaskState(
            agent_type=self.agent_type,
            ds_level=ds_level,
            hardened=hardened,
            go_bag=self.go_bag,
            asked_landlord=self.asked_landlord,
            insurable=self.insurable,
            present=self.ev.present,
            departed=self.ev.departed,
            caught=self.ev.caught or self.ev.entrapped,
            prepared=self.ev.prepared,
            warning=self.ev.warning,
        )

    def snapshot(self) -> dict[str, Any]:
        d: dict[str, Any] = {f.name: getattr(self.attrs, f.name) for f in fields(self.attrs)}
        d.update(
            agent_id=self.unique_id,
            slot=self.slot,
            agent_type=self.agent_type,
            structure_id=self.structure_id,
            insured=self.insured,
            insurable=self.insurable,
            go_bag=self.go_bag,
            year_joined=self.year_joined,
        )
        return d


class Homeowner(Household):
    agent_type = "homeowner"


class Renter(Household):
    agent_type = "renter"


class SecondHomeOwner(Household):
    agent_type = "second_home"


class Tourist(Household):
    agent_type = "tourist"


AGENT_CLASSES: dict[str, type[Household]] = {
    "homeowner": Homeowner,
    "renter": Renter,
    "second_home": SecondHomeOwner,
    "tourist": Tourist,
}
