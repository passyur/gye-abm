"""Non-household actors. Fixed rules in Phase 1, behind small interfaces so they
can become decision-making agents later (same backend seam)."""

from __future__ import annotations

import numpy as np

from gye_abm.agents.actions import DS_LEVELS
from gye_abm.config import (
    InsurerConfig,
    LandlordConfig,
    LandManagerConfig,
    PolicyConfig,
)
from gye_abm.policy.levers import landlords_eligible

BURNABLE_FOR_TREATMENT = (1, 2, 3, 4)  # grass, sagebrush, lodgepole, mixed_conifer


class Insurer:
    """Premium from cell risk and mitigation; non-renewal above a risk threshold."""

    def __init__(self, cfg: InsurerConfig, policy: PolicyConfig) -> None:
        self.cfg = cfg
        self.discount = policy.insurance.discount
        self.threshold = (
            policy.insurance.nonrenewal_threshold
            if policy.insurance.nonrenewal_threshold is not None
            else cfg.nonrenewal_threshold
        )
        self.mitigated_level = DS_LEVELS.index(cfg.mitigated_level)

    def premium(self, risk: float, ds_level: int) -> float:
        p = self.cfg.base_premium * (1.0 + self.cfg.risk_loading * risk)
        if ds_level >= self.mitigated_level:
            p *= 1.0 - self.discount
        return p

    def renews(self, risk: float, ds_level: int) -> bool:
        return not (risk > self.threshold and ds_level < self.mitigated_level)


class LandManager:
    """Treats a fixed number of cells per year with fuel reduction."""

    def __init__(self, cfg: LandManagerConfig) -> None:
        self.cfg = cfg

    def treat(
        self,
        fuel: np.ndarray,
        dist_to_developed: np.ndarray,
        treated_year: np.ndarray,
        year: int,
        rng: np.random.Generator,
    ) -> int:
        """Mark cells treated this year in ``treated_year`` (in place). Returns count."""
        c = self.cfg
        expired = (treated_year < 0) | (year - treated_year >= c.treatment_years)
        cand = np.isin(fuel, BURNABLE_FOR_TREATMENT) & expired
        if c.placement == "town_buffer":
            cand &= (dist_to_developed > 0) & (dist_to_developed <= c.buffer_width)
        idx = np.flatnonzero(cand)
        n = min(c.cells_per_year, idx.size)
        if n == 0:
            return 0
        # rank-based choice: a fixed-size draw keeps the stream's consumption stable
        keys = rng.random(fuel.size)
        chosen = idx[np.argsort(keys[idx], kind="stable")[:n]]
        treated_year.ravel()[chosen] = year
        return n

    def multiplier(self, treated_year: np.ndarray, year: int) -> np.ndarray:
        active = (treated_year >= 0) & (year - treated_year < self.cfg.treatment_years)
        return np.where(active, self.cfg.treatment_factor, 1.0).astype(np.float32)


class Landlords:
    """Landlords answer tenant requests to mitigate with a fixed probability."""

    def __init__(self, cfg: LandlordConfig, policy: PolicyConfig) -> None:
        self.p = cfg.compliance_p + (
            cfg.subsidy_compliance_boost if landlords_eligible(policy) else 0.0
        )
        self.p = float(np.clip(self.p, 0.0, 1.0))

    def complies(self, u: float) -> bool:
        return u < self.p
