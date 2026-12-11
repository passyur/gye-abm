"""The hidden data-generating process (``TruthModel``).

A random-utility model whose coefficients are drawn once per scenario (seed) and
vary across people (random intercepts plus log-normal random slopes, which keep
each person's slope signs equal to the scenario's). Coefficient signs encode the
named stylized facts; :data:`FACT_COEFFICIENTS` says which coefficients each fact
controls, and ``truth.facts`` switches each one ``on``, ``off`` or ``flipped``.

The behavioral and LLM backends never see this module's parameters, only the
data it generates in the survey schema.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from gye_abm.agents.actions import Action, DecisionKind, MaskState, build_mask
from gye_abm.config import STYLIZED_FACTS, Config
from gye_abm.policy.levers import gross_prices
from gye_abm.seeding import Seeds, Stream
from gye_abm.truth.data import Respondent, SurveyData, SurveyDesign, premium_saving
from gye_abm.truth.schema import WARNING_LEVELS

FACT_COEFFICIENTS: dict[str, list[tuple[str, str]]] = {
    "experience": [
        ("mitigation", "prior_fire_exp"),
        ("evacuation", "prior_fire_exp"),
        ("delay", "prior_fire_exp"),
    ],
    "renters_mitigate_less": [("mitigation", "renter")],
    "tourists_later_worse_routes": [
        ("evacuation", "tourist"),
        ("evacuation", "tourist_official_route"),
        ("delay", "tourist"),
    ],
    "social_influence": [
        ("mitigation", "neighbors_mitigated"),
        ("evacuation", "neighbors_left"),
        ("delay", "neighbors_left"),
    ],
    "cost_income_subsidy": [("mitigation", "cost_share"), ("mitigation", "cost_share_x_subsidy")],
    "vivid_cues_shrink_delay": [("delay", "cue_smoke"), ("delay", "cue_flames")],
}
assert set(FACT_COEFFICIENTS) == set(STYLIZED_FACTS)

# person-level random slope groups
SLOPES = ("mit_exp", "mit_social", "mit_cost", "evac_warn", "evac_cue", "evac_social")
NOT_DRAWN = {"person_sd", "noise_sd"}
# Added after M8: drawn from its own stream, so every other coefficient of a scenario
# is what it was before.
DRAWN_APART = ("mitigation", "premium_saving")


@dataclass(frozen=True)
class Person:
    eta_mit: float
    eta_evac: float
    nu_delay: float
    slope: dict[str, float]


class TruthModel:
    """Generates choices for a :class:`SurveyDesign` from the hidden DGP."""

    def __init__(self, cfg: Config, seed: int | None = None) -> None:
        self.cfg = cfg
        self.t = cfg.truth
        self.seed = cfg.seed if seed is None else seed
        self.seeds = Seeds(self.seed)
        g = self.seeds.rng(Stream.TRUTH_COEF, 0)
        self.coef: dict[str, dict[str, float]] = {}
        for group in ("mitigation", "evacuation", "delay"):
            src: dict[str, float] = getattr(self.t, group)
            drawn = {}
            for k in sorted(src):  # sorted: draw order independent of dict order
                if (group, k) == DRAWN_APART:
                    continue
                mult = (
                    1.0 if k in NOT_DRAWN else abs(1.0 + self.t.scenario_sd * g.standard_normal())
                )
                drawn[k] = src[k] * mult
            self.coef[group] = drawn
        z = self.seeds.rng(Stream.TRUTH_COEF, 1).standard_normal()
        self.coef["mitigation"]["premium_saving"] = self.t.mitigation["premium_saving"] * abs(
            1.0 + self.t.scenario_sd * float(z)
        )
        for fact, state in self.t.facts.items():
            for group, k in FACT_COEFFICIENTS[fact]:
                if state == "flipped":
                    self.coef[group][k] = -self.coef[group][k]
                elif state == "off":
                    self.coef[group][k] = 0.0

    # ------------------------------------------------------------- people

    def person(self, rid: int) -> Person:
        g = self.seeds.rng(Stream.TRUTH_CHOICE, 0, rid)
        tau = self.t.heterogeneity_sd
        z = g.standard_normal(len(SLOPES))
        return Person(
            eta_mit=float(g.normal(0, self.t.person_sd)),
            eta_evac=float(g.normal(0, self.t.person_sd)),
            nu_delay=float(g.normal(0, self.coef["delay"]["person_sd"])),
            slope={
                k: math.exp(tau * float(zi) - tau * tau / 2)
                for k, zi in zip(SLOPES, z, strict=True)
            },
        )

    # --------------------------------------------------------- mitigation

    def mitigation_utility(
        self,
        r: Respondent,
        p: Person,
        action: str,
        ds_level: int,
        neighbors_pct: float,
        subsidy_pct: float,
        saving_usd: float = 0.0,
    ) -> tuple[float, float]:
        """Return (utility, gross cost in USD) of taking ``action`` this year."""
        c = self.coef["mitigation"]
        a = r.attrs
        income = self.cfg.costs.income_by_band[a.income_band - 1]
        cost = gross_prices(r.agent_type, ds_level, a.property_manager, self.cfg.costs)[action]
        cs = cost / income
        u = (
            c[f"alpha_{action}"]
            + c["risk_perception"] * (a.risk_perception - 3)
            + p.slope["mit_exp"] * c["prior_fire_exp"] * float(a.prior_fire_exp)
            + c["renter"] * float(r.tenure == "rent")
            + c["second_home"] * float(r.tenure == "second_home")
            + p.slope["mit_social"] * c["neighbors_mitigated"] * neighbors_pct / 100.0
            + p.slope["mit_cost"]
            * (c["cost_share"] * cs + c["cost_share_x_subsidy"] * cs * subsidy_pct / 100.0)
            + p.eta_mit
        )
        if saving_usd:
            u += p.slope["mit_cost"] * c["premium_saving"] * saving_usd / income
        return u, cost

    def _mitigation(self, design: SurveyDesign) -> pl.DataFrame:
        ctx = {
            (row["id"], row["year"]): row
            for row in design.mitigation_contexts.iter_rows(named=True)
        }
        comply = self.cfg.landlords.compliance_p
        rows: list[dict[str, Any]] = []
        for r in design.respondents:
            if r.agent_type == "tourist":
                continue
            p = self.person(r.id)
            g = self.seeds.rng(Stream.TRUTH_CHOICE, 1, r.id)
            ds, hardened, go_bag = 0, False, False
            for year in range(1, self.t.recall_years + 1):
                cx = ctx[(r.id, year)]
                mask = build_mask(
                    DecisionKind.MITIGATION,
                    MaskState(r.agent_type, ds_level=ds, hardened=hardened, go_bag=go_bag),
                )
                taken_now: list[str] = []
                for act in mask.allowed:
                    if act is Action.NO_ACTION:
                        continue
                    a = str(act)
                    disc = cx.get("premium_discount_pct")
                    saving = (
                        0.0
                        if disc is None
                        else premium_saving(self.cfg, r.agent_type, r.insured, ds, a, disc)
                    )
                    u, cost = self.mitigation_utility(
                        r, p, a, ds, cx["neighbors_mitigated_pct"], cx["subsidy_pct"], saving
                    )
                    taken = bool(g.random() < 1.0 / (1.0 + math.exp(-u)))
                    if taken:
                        taken_now.append(a)
                    rows.append(
                        {
                            "id": r.id,
                            "action": a,
                            "taken": taken,
                            "year": year,
                            "neighbors_mitigated_pct": cx["neighbors_mitigated_pct"],
                            "subsidy_pct": cx["subsidy_pct"],
                            "cost_usd": float(cost),
                            **({} if disc is None else {"premium_saving_usd": saving}),
                        }
                    )
                if "ds_full" in taken_now:
                    ds = 2
                elif "ds_basic" in taken_now:
                    ds = max(ds, 1)
                hardened = hardened or "harden" in taken_now
                go_bag = go_bag or "go_bag" in taken_now
                if "ask_landlord" in taken_now and design.landlord_u[(r.id, year)] < comply:
                    ds = max(ds, 1)
        return pl.DataFrame(rows)

    # --------------------------------------------------------- evacuation

    def evacuation_utilities(
        self, r: Respondent, p: Person, warning: str, cues: str, neighbors_left_pct: float
    ) -> dict[str, float]:
        """Utility of each legal event action (wait_and_see = 0 is the reference)."""
        c = self.coef["evacuation"]
        a = r.attrs
        tourist = float(r.agent_type == "tourist")
        warn = c[f"warn_{warning}"] if warning != "none" else 0.0
        cue = c[f"cue_{cues}"] if cues != "none" else 0.0
        S = (
            p.slope["evac_warn"] * warn
            + p.slope["evac_cue"] * cue
            + p.slope["evac_social"] * c["neighbors_left"] * neighbors_left_pct / 100.0
            + c["prior_fire_exp"] * float(a.prior_fire_exp)
            + c["tourist"] * tourist
            + c["risk_perception"] * (a.risk_perception - 3)
            + p.eta_evac
        )
        mob = float(a.mobility_limit)
        full = {
            "wait_and_see": 0.0,
            "evacuate_own": c["alpha_evacuate"] + S,
            "evacuate_official": c["alpha_evacuate"]
            + S
            + c["official_route"]
            + c["tourist_official_route"] * tourist,
            "leave_early": c["alpha_leave_early"] + 0.6 * S,
            "prepare": c["alpha_prepare"] + 0.5 * S,
            "defend": c["alpha_defend"] + 0.3 * S + c["mobility_defend"] * mob,
            "shelter_in_place": c["alpha_shelter"] + c["mobility_shelter"] * mob + 0.3 * cue,
        }
        mask = build_mask(
            DecisionKind.EVENT, MaskState(r.agent_type, warning=WARNING_LEVELS[warning])
        )
        return {str(act): full[str(act)] for act in mask.allowed}

    def log_delay_mean(
        self, r: Respondent, p: Person, warning: str, cues: str, neighbors_left_pct: float
    ) -> float:
        d = self.coef["delay"]
        a = r.attrs
        return (
            d["intercept_log_min"]
            + (d[f"warn_{warning}"] if warning != "none" else 0.0)
            + (d[f"cue_{cues}"] if cues != "none" else 0.0)
            + d["prior_fire_exp"] * float(a.prior_fire_exp)
            + d["tourist"] * float(r.agent_type == "tourist")
            + d["neighbors_left"] * neighbors_left_pct / 100.0
            + p.nu_delay
        )

    def _vignettes(self, design: SurveyDesign) -> pl.DataFrame:
        by_id = {r.id: r for r in design.respondents}
        rows: list[dict[str, Any]] = []
        sd = self.coef["delay"]["noise_sd"]
        persons: dict[int, Person] = {}
        for v in design.vignette_designs.iter_rows(named=True):
            r = by_id[v["id"]]
            p = persons.setdefault(r.id, self.person(r.id))
            g = self.seeds.rng(Stream.TRUTH_CHOICE, 2, r.id, v["vignette_id"])
            util = self.evacuation_utilities(
                r, p, v["warning_level"], v["cues"], v["neighbors_left_pct"]
            )
            names = list(util)
            gumbel = g.gumbel(size=len(names))
            choice = names[int(np.argmax(np.array([util[n] for n in names]) + gumbel))]
            mu = self.log_delay_mean(r, p, v["warning_level"], v["cues"], v["neighbors_left_pct"])
            delay = float(np.clip(math.exp(mu + sd * g.standard_normal()), 1.0, 720.0))
            rows.append({**v, "choice": choice, "stated_delay_min": round(delay, 1)})
        return pl.DataFrame(rows)

    # ---------------------------------------------------------------- API

    def respond(self, design: SurveyDesign) -> SurveyData:
        return SurveyData(
            {
                "respondents": design.respondents_table(),
                "mitigation_actions": self._mitigation(design),
                "vignettes": self._vignettes(design),
            },
            meta={"source": "truth", "seed": self.seed, "facts": dict(self.t.facts)},
        )


def generate(cfg: Config, seed: int | None = None) -> tuple[SurveyDesign, SurveyData]:
    """Design plus truth answers, in one call."""
    from gye_abm.truth.data import make_design

    design = make_design(cfg, seed)
    return design, TruthModel(cfg, seed).respond(design)
