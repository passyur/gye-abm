"""What an agent observes. Every backend reads only from :class:`Observation`.

Agents never see the true fire path ahead: only current cues, warnings, social
information and their own state and memory.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from types import MappingProxyType
from typing import Any

from gye_abm.agents.actions import DecisionKind, WarningLevel


@dataclass(frozen=True, slots=True)
class MemoryEntry:
    year: int
    kind: str  # fire_nearby | warned | evacuated | caught | lost_home | moved_in
    value: float = 1.0


@dataclass(frozen=True, slots=True)
class Profile:
    """Attributes of a household; fixed within a year. ``None`` = not applicable."""

    agent_type: str
    years_in_area: float
    prior_fire_exp: bool
    income_band: int
    hh_size: int
    mobility_limit: bool
    risk_perception: float  # 1..5, updated yearly from experience
    has_vehicle: bool
    structure_id: int  # -1 for campers
    # renter
    lease_years: float | None = None
    landlord_id: int | None = None
    seasonal: bool | None = None
    # second home
    share_present: float | None = None
    property_manager: bool | None = None
    # tourist
    stay_days: float | None = None
    familiarity: int | None = None
    lodging_type: str | None = None  # lodging | camp
    group_size: int | None = None


@dataclass(frozen=True, slots=True)
class PolicyContext:
    """Policy in force, as it applies to this agent."""

    name: str
    subsidy_share: float
    subsidy_eligible: bool
    code_required_ds: str
    code_enforcement_p: float
    insurance_discount: float
    landlord_requirement_share: float
    tourist_alerts: bool


_EMPTY: Mapping[str, float] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class Observation:
    # identity and timing
    agent_id: int
    slot: int
    kind: DecisionKind
    year: int
    event_index: int | None
    tick: int | None
    tick_minutes: float
    # own state
    profile: Profile
    income: float
    ds_level: int
    hardened: bool
    go_bag: bool
    insured: bool
    insurable: bool
    prepared: bool
    defending: bool
    location: tuple[int, int]
    memory: tuple[MemoryEntry, ...]
    # local cues
    weather: str
    smoke_visible: bool = False
    flames_visible: bool = False
    dist_to_fire: float | None = None  # cells to nearest burning cell; None if no fire
    # social cues
    share_neighbors_mitigated: float = 0.0
    share_neighbors_evacuated: float = 0.0
    # official information
    warning: WarningLevel = WarningLevel.NONE
    # policy and prices
    policy: PolicyContext | None = None
    prices: Mapping[str, float] = field(default=_EMPTY)  # net cost per action, after subsidy
    premium: float = 0.0
    premium_if_mitigated: float = 0.0
    lost_home_this_year: bool = False

    # ---- convenience summaries of memory (derived, so every backend sees the same)

    def fires_nearby(self, within_years: int | None = None) -> int:
        return sum(
            1
            for m in self.memory
            if m.kind == "fire_nearby"
            and (within_years is None or self.year - m.year <= within_years)
        )

    def ever(self, kind: str) -> bool:
        return any(m.kind == kind for m in self.memory)

    def to_dict(self) -> dict[str, Any]:
        """Flat-ish dict for logging and for feature / prompt renderers."""
        d = {
            k: getattr(self, k)
            for k in self.__dataclass_fields__
            if k not in ("profile", "memory", "policy", "prices")
        }
        d.update({f"p_{k}": v for k, v in asdict(self.profile).items()})
        if self.policy is not None:
            d.update({f"pol_{k}": v for k, v in asdict(self.policy).items()})
        d["memory"] = [(m.year, m.kind, m.value) for m in self.memory]
        d["prices"] = dict(self.prices)
        d["kind"] = str(self.kind)
        d["warning"] = int(self.warning)
        return d
