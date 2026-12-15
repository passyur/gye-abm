"""Reproducible population draws from a :class:`PopulationSpec`.

Draw functions take an explicit generator. The model addresses generators by
slot (structure id or tourist index), so the household that occupies a slot
does not depend on what any other household decided.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence

import numpy as np

from gye_abm.agents.household import Attrs
from gye_abm.config import HouseholdDist, PopulationSpec, TouristDist


@functools.lru_cache(maxsize=64)
def _cdf_of(p: tuple[float, ...]) -> np.ndarray:
    pa = np.asarray(p, dtype=float)
    pa = pa / pa.sum()
    cdf = pa.cumsum()
    cdf /= cdf[-1]
    cdf.flags.writeable = False
    return cdf


def _cat(rng: np.random.Generator, p: Sequence[float]) -> int:
    cdf = _cdf_of(tuple(p))
    return int(cdf.searchsorted(rng.random(), side="right")) + 1


def draw_household(agent_type: str, spec: PopulationSpec, rng: np.random.Generator) -> Attrs:
    d: HouseholdDist = getattr(spec, agent_type)
    a = Attrs(
        years_in_area=float(rng.exponential(d.years_in_area_mean)),
        prior_fire_exp=bool(rng.random() < d.prior_fire_exp_p),
        income_band=_cat(rng, d.income_band_p),
        hh_size=_cat(rng, d.hh_size_p),
        mobility_limit=bool(rng.random() < d.mobility_limit_p),
        risk_perception=float(_cat(rng, d.risk_perception_p)),
        has_vehicle=bool(rng.random() < d.vehicle_p),
    )
    if agent_type == "renter":
        a.lease_years = 0.25 + float(rng.exponential(spec.renter_extra.lease_years_mean))
        a.seasonal = bool(rng.random() < spec.renter_extra.seasonal_p)
    elif agent_type == "second_home":
        x = spec.second_home_extra
        a.share_present = float(rng.beta(x.share_present_alpha, x.share_present_beta))
        a.property_manager = bool(rng.random() < x.property_manager_p)
    return a


def draw_insured(agent_type: str, spec: PopulationSpec, rng: np.random.Generator) -> bool:
    d: HouseholdDist = getattr(spec, agent_type)
    return bool(rng.random() < d.insured_p)


def draw_tourist(spec: PopulationSpec, rng: np.random.Generator, lodging_type: str) -> Attrs:
    t: TouristDist = spec.tourist
    return Attrs(
        years_in_area=0.0,
        prior_fire_exp=False,
        income_band=3,
        hh_size=0,
        mobility_limit=False,
        risk_perception=float(_cat(rng, t.risk_perception_p)),
        has_vehicle=bool(rng.random() < t.vehicle_p),
        stay_days=0.5 + float(rng.exponential(t.stay_days_mean)),
        familiarity=_cat(rng, t.familiarity_p),
        lodging_type=lodging_type,
        group_size=_cat(rng, t.group_size_p),
    )


def assign_tenure(n_residences: int, spec: PopulationSpec, rng: np.random.Generator) -> list[str]:
    n_own = round(spec.owner_share * n_residences)
    n_rent = round(spec.renter_share * n_residences)
    n_second = n_residences - n_own - n_rent
    labels = ["homeowner"] * n_own + ["renter"] * n_rent + ["second_home"] * n_second
    perm = rng.permutation(n_residences)
    return [labels[i] for i in perm]


def expected_hh_size(d: HouseholdDist) -> float:
    p = np.asarray(d.hh_size_p, float)
    return float((np.arange(1, len(p) + 1) * p).sum() / p.sum())


def tourist_group_rate(spec: PopulationSpec, tenure: list[str]) -> float:
    """Expected number of tourist groups in a season.

    Uses *expected* resident persons (full-time owners and renters) so the tourist
    count is exogenous: it cannot depend on who moved because of a decision.
    """
    n_own = sum(1 for t in tenure if t == "homeowner")
    n_rent = sum(1 for t in tenure if t == "renter")
    persons = n_own * expected_hh_size(spec.homeowner) + n_rent * expected_hh_size(spec.renter)
    g = np.asarray(spec.tourist.group_size_p, float)
    mean_group = float((np.arange(1, len(g) + 1) * g).sum() / g.sum())
    return spec.tourist_ratio * persons / mean_group
