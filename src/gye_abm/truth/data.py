"""Survey design (what each respondent is asked) and survey data (their answers)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from gye_abm.agents.actions import Action
from gye_abm.agents.household import Attrs
from gye_abm.agents.population import draw_household, draw_insured, draw_tourist
from gye_abm.config import Config, InsuranceDiscountPolicy, PolicyConfig
from gye_abm.policy.actors import Insurer
from gye_abm.policy.levers import OWNER_TYPES
from gye_abm.seeding import Seeds, Stream
from gye_abm.truth.schema import TENURE_TO_TYPE, ValidationReport, validate_tables

WARNINGS = ("none", "ready", "set", "go")
CUES = ("none", "smoke", "flames")
NEIGHBORS_LEFT = (0.0, 25.0, 50.0, 75.0)
SUBSIDY_LEVELS = (0.0, 25.0, 50.0, 75.0)
SUBSIDY_P = (0.4, 0.2, 0.2, 0.2)
PREMIUM_DISCOUNTS = (0.0, 10.0, 20.0, 30.0)  # percent off when mitigated
PREMIUM_DISCOUNT_P = (0.4, 0.2, 0.2, 0.2)
SURVEY_RISK = 0.5  # cell risk assumed when quoting premiums to survey respondents
# the actions an insurer rewards: they take a home from no defensible space to some
PREMIUM_ACTIONS = (Action.DS_BASIC, Action.DS_FULL)


def discount_policy(discount_pct: float) -> PolicyConfig:
    return PolicyConfig(insurance=InsuranceDiscountPolicy(discount=discount_pct / 100))


def premium_saving(
    cfg: Config, agent_type: str, insured: bool, ds_level: int, action: str, discount_pct: float
) -> float:
    """What a respondent is told their yearly premium would fall by, in USD."""
    if not insured or ds_level or agent_type not in OWNER_TYPES or discount_pct <= 0:
        return 0.0
    if action not in PREMIUM_ACTIONS:
        return 0.0
    ins = Insurer(cfg.insurer, discount_policy(discount_pct))
    return ins.premium(SURVEY_RISK, 0) - ins.premium(SURVEY_RISK, 1)


@dataclass(frozen=True)
class Respondent:
    id: int
    tenure: str
    agent_type: str
    attrs: Attrs
    insured: bool
    weight: float | None = None

    def row(self) -> dict[str, Any]:
        a = self.attrs
        visitor = self.tenure == "visitor"
        return {
            "id": self.id,
            "tenure": self.tenure,
            "years_in_area": round(float(a.years_in_area), 1),
            "prior_fire_exp": bool(a.prior_fire_exp),
            "income_band": int(a.income_band),
            "hh_size": int(a.group_size if visitor and a.group_size else a.hh_size),
            "mobility_limit": bool(a.mobility_limit),
            "risk_perception_1to5": round(a.risk_perception),
            "insured": bool(self.insured),
            "has_vehicle": bool(a.has_vehicle),
            "familiarity_1to5": a.familiarity if visitor else None,
            **({} if self.weight is None else {"weight": float(self.weight)}),
        }


@dataclass(frozen=True)
class Asked:
    """What a real respondent faced in one year: their home's state, and for each option the
    survey put to them, the context columns it quoted (those it has; see ``OPTIONAL_MIT``)."""

    ds: int
    hardened: bool
    go_bag: bool
    quoted: dict[str, dict[str, float]]

    def column(self, name: str) -> dict[str, float]:
        """Option -> quoted value; empty if the survey did not ask."""
        return {a: q[name] for a, q in self.quoted.items() if name in q}


@dataclass
class SurveyDesign:
    """Respondents plus the situations put to them. Contains no choices."""

    seed: int
    respondents: list[Respondent]
    # id, year, neighbors_mitigated_pct, subsidy_pct (and premium_discount_pct, if asked)
    mitigation_contexts: pl.DataFrame
    vignette_designs: pl.DataFrame  # id, vignette_id, warning_level, cues, neighbors_left_pct
    landlord_u: dict[tuple[int, int], float]  # (id, year) -> uniform for landlord compliance
    # real surveys: (id, year) -> the situation as it was. None: homes evolve with the answers
    asked: dict[tuple[int, int], Asked] | None = None

    def respondents_table(self) -> pl.DataFrame:
        return pl.DataFrame([r.row() for r in self.respondents])

    def subset(self, ids: set[int]) -> SurveyDesign:
        return SurveyDesign(
            seed=self.seed,
            respondents=[r for r in self.respondents if r.id in ids],
            mitigation_contexts=self.mitigation_contexts.filter(pl.col("id").is_in(list(ids))),
            vignette_designs=self.vignette_designs.filter(pl.col("id").is_in(list(ids))),
            landlord_u={k: v for k, v in self.landlord_u.items() if k[0] in ids},
            asked=None
            if self.asked is None
            else {k: v for k, v in self.asked.items() if k[0] in ids},
        )


def make_design(cfg: Config, seed: int | None = None) -> SurveyDesign:
    """Draw respondents (from the same PopulationSpec as the simulation) and their
    mitigation contexts and vignette designs. Deterministic in (cfg, seed)."""
    seed = cfg.seed if seed is None else seed
    t = cfg.truth
    seeds = Seeds(seed)
    spec = cfg.pop_spec
    g = seeds.rng(Stream.TRUTH_DESIGN, 0)
    tenures = list(t.tenure_shares)
    p = np.array([t.tenure_shares[k] for k in tenures])
    draws = g.choice(len(tenures), size=t.n_respondents, p=p / p.sum())

    respondents: list[Respondent] = []
    mit_rows: list[dict[str, Any]] = []
    vig_rows: list[dict[str, Any]] = []
    landlord_u: dict[tuple[int, int], float] = {}
    for i in range(t.n_respondents):
        tenure = tenures[int(draws[i])]
        atype = TENURE_TO_TYPE[tenure]
        r = seeds.rng(Stream.TRUTH_DESIGN, 1, i)
        if atype == "tourist":
            attrs = draw_tourist(spec, r, "lodging" if r.random() < 0.6 else "camp")
            insured = False
        else:
            attrs = draw_household(atype, spec, r)
            insured = draw_insured(atype, spec, r)
        respondents.append(Respondent(i, tenure, atype, attrs, insured))
        if atype != "tourist":
            # its own stream, so asking about premiums changes no other question
            q = seeds.rng(Stream.TRUTH_DESIGN, 2, i) if t.premium_question else None
            for year in range(1, t.recall_years + 1):
                mit_rows.append(
                    {
                        "id": i,
                        "year": year,
                        "neighbors_mitigated_pct": float(round(r.uniform(0, 100))),
                        "subsidy_pct": float(
                            SUBSIDY_LEVELS[r.choice(len(SUBSIDY_LEVELS), p=SUBSIDY_P)]
                        ),
                    }
                )
                if q is not None:
                    mit_rows[-1]["premium_discount_pct"] = float(
                        PREMIUM_DISCOUNTS[q.choice(len(PREMIUM_DISCOUNTS), p=PREMIUM_DISCOUNT_P)]
                    )
                landlord_u[(i, year)] = float(r.random())
        for v in range(t.n_vignettes):
            vig_rows.append(
                {
                    "id": i,
                    "vignette_id": v,
                    "warning_level": WARNINGS[r.integers(4)],
                    "cues": CUES[r.integers(3)],
                    "neighbors_left_pct": NEIGHBORS_LEFT[r.integers(4)],
                }
            )
    return SurveyDesign(
        seed=seed,
        respondents=respondents,
        mitigation_contexts=pl.DataFrame(mit_rows),
        vignette_designs=pl.DataFrame(vig_rows),
        landlord_u=landlord_u,
    )


@dataclass
class SurveyData:
    """Answers in the survey schema, plus provenance (who answered: truth or a backend)."""

    tables: dict[str, pl.DataFrame]
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def respondents(self) -> pl.DataFrame:
        return self.tables["respondents"]

    @property
    def mitigation(self) -> pl.DataFrame:
        return self.tables["mitigation_actions"]

    @property
    def vignettes(self) -> pl.DataFrame:
        return self.tables["vignettes"]

    def validate(self) -> ValidationReport:
        return validate_tables(self.tables)

    def subset(self, ids: set[int]) -> SurveyData:
        lst = list(ids)
        return SurveyData(
            {
                k: v.filter(pl.col("id").is_in(lst)) if "id" in v.columns else v
                for k, v in self.tables.items()
            },
            dict(self.meta),
        )

    def write(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        for name, df in self.tables.items():
            df.write_parquet(directory / f"{name}.parquet")
        return directory


def split_ids(ids: list[int], test_share: float, seed: int) -> tuple[set[int], set[int]]:
    """Respondent-level fit/test split (validation protocol step 1)."""
    g = np.random.default_rng(np.random.SeedSequence(entropy=seed, spawn_key=(99,)))
    perm = g.permutation(np.asarray(sorted(ids)))
    n_test = round(test_share * len(perm))
    return {int(x) for x in perm[n_test:]}, {int(x) for x in perm[:n_test]}
