"""Stylized-fact suite: one pass/fail test per fact, with effect sizes and
respondent-clustered bootstrap confidence intervals.

Works on any dataset in the survey schema: truth output, a backend's answers to
the same design, or (later) real survey data. Each fact is checked through
regression-adjusted coefficients rather than raw differences, because the
covariates are correlated by design (renters have less fire experience, visitors
are all unfamiliar), so a raw difference could hide a flipped fact.

Four models are fitted on every bootstrap replicate:

* ``mit``   logit: action taken ~ action dummies + person + context
* ``evac``  logit: evacuate now vs wait-and-see (the alternatives all types share)
            ~ warning + cues + social + person
* ``route`` logit: chose the official route (among evacuees who were warned)
* ``delay`` OLS:   log stated delay ~ same covariates as ``evac``, among
            respondents whose first choice was wait-and-see or prepare (the fact
            is about *wait-and-see* delay; for a backend it is the probed time to
            leave). Tobit instead of OLS when rows are flagged censored.

A check passes when its CI lies entirely on the expected side of zero. A fact
passes when all of its testable checks pass.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import polars as pl

from gye_abm.config import STYLIZED_FACTS, Config
from gye_abm.metrics.regression import (
    ClusterIndex,
    Fit,
    bootstrap,
    fit_logit,
    fit_ols,
    fit_tobit,
    percentile_ci,
)
from gye_abm.render.features import row_weights
from gye_abm.truth.schema import EVACUATE_CHOICES, WAIT_CHOICES

# (fact, model, coefficient, expected sign)
CHECKS: list[tuple[str, str, str, int]] = [
    ("experience", "mit", "exp", +1),
    ("experience", "evac", "exp", +1),
    ("experience", "delay", "exp", -1),
    ("renters_mitigate_less", "mit", "renter", -1),
    ("tourists_later_worse_routes", "evac", "tourist", -1),
    ("tourists_later_worse_routes", "route", "tourist", -1),
    ("tourists_later_worse_routes", "delay", "tourist", +1),
    ("social_influence", "mit", "neighbors", +1),
    ("social_influence", "evac", "neighbors", +1),
    ("cost_income_subsidy", "mit", "cost_share", -1),
    ("cost_income_subsidy", "mit", "cost_share_x_subsidy", +1),
    ("vivid_cues_shrink_delay", "delay", "cue_flames", -1),
    ("vivid_cues_shrink_delay", "delay", "flames_minus_smoke", -1),
]
assert {c[0] for c in CHECKS} == set(STYLIZED_FACTS)

FACT_TEXT = {
    "experience": "Past fire experience raises mitigation and speeds evacuation",
    "renters_mitigate_less": "Renters mitigate less than owners",
    "tourists_later_worse_routes": "Tourists respond later and choose routes worse",
    "social_influence": "Neighbours' mitigation and evacuation raise one's own",
    "cost_income_subsidy": "Cost relative to income lowers mitigation; subsidies offset it",
    "vivid_cues_shrink_delay": "Wait-and-see delay shrinks as cues become more vivid",
}


@dataclass(frozen=True)
class Check:
    fact: str
    model: str
    coef: str
    expected: int
    estimate: float | None
    ci_lo: float | None
    ci_hi: float | None
    status: str  # pass | fail | n/a

    @property
    def opposite(self) -> bool:
        """CI entirely on the wrong side of zero (a reversed effect, not just a weak one)."""
        if self.ci_lo is None or self.ci_hi is None:
            return False
        return (self.ci_hi < 0) if self.expected > 0 else (self.ci_lo > 0)


@dataclass
class FactResult:
    fact: str
    status: str
    checks: list[Check] = field(default_factory=list)


@dataclass
class SuiteResult:
    facts: dict[str, FactResult]
    n_respondents: int
    reps: int
    meta: dict[str, Any] = field(default_factory=dict)

    def status(self, fact: str) -> str:
        return self.facts[fact].status

    def to_frame(self) -> pl.DataFrame:
        rows = []
        for fr in self.facts.values():
            for c in fr.checks:
                rows.append({**asdict(c), "fact_status": fr.status})
        return pl.DataFrame(rows)


# ------------------------------------------------------------------- designs


@dataclass
class _Design:
    X: np.ndarray
    y: np.ndarray
    ids: np.ndarray
    names: tuple[str, ...]
    kind: str  # logit | ols | tobit
    cens: np.ndarray | None = None  # right-censoring flags (tobit)
    w: np.ndarray | None = None  # survey weights


def _keep_identified(X: np.ndarray, names: list[str]) -> tuple[np.ndarray, tuple[str, ...]]:
    keep = [0] + [j for j in range(1, X.shape[1]) if np.ptp(X[:, j]) > 0]
    return X[:, keep], tuple(names[j] for j in keep)


def _designs(tables: dict[str, pl.DataFrame], cfg: Config) -> dict[str, _Design]:
    resp = tables["respondents"]
    income = cfg.costs.income_by_band
    people = resp.select(
        "id",
        (pl.col("risk_perception_1to5") - 3).cast(pl.Float64).alias("rp_c"),
        pl.col("prior_fire_exp").cast(pl.Float64).alias("exp"),
        (pl.col("tenure") == "rent").cast(pl.Float64).alias("renter"),
        (pl.col("tenure") == "second_home").cast(pl.Float64).alias("second_home"),
        (pl.col("tenure") == "visitor").cast(pl.Float64).alias("tourist"),
        pl.col("mobility_limit").cast(pl.Float64).alias("mobility"),
        pl.col("income_band")
        .map_elements(lambda b: income[b - 1], return_dtype=pl.Float64)
        .alias("income"),
    )
    out: dict[str, _Design] = {}

    m = tables["mitigation_actions"].join(people, on="id", how="inner")
    if m.height:
        cols = ["const", "act_ds_basic", "act_ds_full", "act_harden", "act_ask_landlord"]
        cols += ["rp_c", "exp", "renter", "second_home"]
        exprs = [pl.lit(1.0).alias("const")] + [
            (pl.col("action") == a[4:]).cast(pl.Float64).alias(a) for a in cols[1:5]
        ]
        exprs += [pl.col(c) for c in cols[5:]]
        has = {
            c: c in m.columns and m[c].null_count() == 0
            for c in ("neighbors_mitigated_pct", "subsidy_pct", "cost_usd", "premium_saving_usd")
        }
        if has["neighbors_mitigated_pct"]:
            cols.append("neighbors")
            exprs.append((pl.col("neighbors_mitigated_pct") / 100).alias("neighbors"))
        if has["cost_usd"]:
            cols.append("cost_share")
            exprs.append((pl.col("cost_usd") / pl.col("income")).alias("cost_share"))
            if has["subsidy_pct"]:
                cols.append("cost_share_x_subsidy")
                exprs.append(
                    (pl.col("cost_usd") / pl.col("income") * pl.col("subsidy_pct") / 100).alias(
                        "cost_share_x_subsidy"
                    )
                )
        if has["premium_saving_usd"]:  # a control, not one of the six facts
            cols.append("premium_saving")
            exprs.append((pl.col("premium_saving_usd") / pl.col("income")).alias("premium_saving"))
        X = m.select(exprs).to_numpy().astype(float)
        X, names = _keep_identified(X, cols)
        out["mit"] = _Design(
            X, m["taken"].cast(pl.Float64).to_numpy(), m["id"].to_numpy(), names, "logit"
        )

    v = tables["vignettes"].join(people, on="id", how="inner")
    if v.height:
        cols = ["const", "warn_ready", "warn_set", "warn_go", "cue_smoke", "cue_flames"]
        cols += ["neighbors", "exp", "tourist", "renter", "second_home", "rp_c", "mobility"]
        exprs = [pl.lit(1.0).alias("const")]
        exprs += [
            (pl.col("warning_level") == w).cast(pl.Float64).alias(f"warn_{w}")
            for w in ("ready", "set", "go")
        ]
        exprs += [
            (pl.col("cues") == c).cast(pl.Float64).alias(f"cue_{c}") for c in ("smoke", "flames")
        ]
        exprs += [(pl.col("neighbors_left_pct") / 100).alias("neighbors")]
        exprs += [pl.col(c) for c in cols[7:]]
        Xv = v.select(exprs).to_numpy().astype(float)
        # Evacuate-now is compared only against wait-and-see, the alternatives every
        # respondent type has. Otherwise choice-set differences (visitors cannot
        # prepare, defend or shelter; only they can leave early) masquerade as
        # preference. Under a random-utility model this conditional logit isolates
        # the evacuation utility.
        common = v["choice"].is_in(["evacuate_official", "evacuate_own", "wait_and_see"]).to_numpy()
        if common.sum() > 20:
            Xe, ne = _keep_identified(Xv[common], cols)
            ye = v["choice"].is_in(list(EVACUATE_CHOICES)).cast(pl.Float64).to_numpy()[common]
            out["evac"] = _Design(Xe, ye, v["id"].to_numpy()[common], ne, "logit")

        sel = (
            v["choice"].is_in(["evacuate_official", "evacuate_own"])
            & (v["warning_level"] != "none")
        ).to_numpy()
        if sel.sum() > 20:
            Xr, nr = _keep_identified(Xv[sel], cols)
            yr = (v["choice"] == "evacuate_official").cast(pl.Float64).to_numpy()[sel]
            out["route"] = _Design(Xr, yr, v["id"].to_numpy()[sel], nr, "logit")

        if "stated_delay_min" in v.columns:
            # wait-and-see delay: respondents who chose to wait or prepare (not to
            # leave at once, and not to stay and defend or shelter)
            d = v["stated_delay_min"].to_numpy()
            waited = v["choice"].is_in(list(WAIT_CHOICES)).to_numpy()
            ok = np.isfinite(d.astype(float)) & (d.astype(float) > 0) & waited
            if ok.sum() > 20:
                Xd, nd = _keep_identified(Xv[ok], cols)
                cens = (
                    v["delay_censored"].fill_null(False).to_numpy()[ok]
                    if "delay_censored" in v.columns
                    else np.zeros(int(ok.sum()), dtype=bool)
                )
                out["delay"] = _Design(
                    Xd,
                    np.log(d[ok].astype(float)),
                    v["id"].to_numpy()[ok],
                    nd,
                    "tobit" if cens.any() else "ols",
                    cens,
                )
    for design in out.values():
        design.w = row_weights(resp, design.ids)
    return out


def _fit(d: _Design, rows: np.ndarray | None = None, start: np.ndarray | None = None) -> Fit:
    X, y = (d.X, d.y) if rows is None else (d.X[rows], d.y[rows])
    w = d.w if d.w is None or rows is None else d.w[rows]
    if d.kind == "logit":
        return fit_logit(X, y, d.names, start=start, w=w)
    if d.kind == "tobit":
        assert d.cens is not None
        c = d.cens if rows is None else d.cens[rows]
        return fit_tobit(X, y, c, d.names, start=start, w=w)
    return fit_ols(X, y, d.names, w)


def _stats(fits: dict[str, Fit]) -> dict[str, float]:
    out: dict[str, float] = {}
    for model, f in fits.items():
        for n, b in zip(f.names, f.coef, strict=True):
            out[f"{model}.{n}"] = float(b)
    if "delay.cue_flames" in out and "delay.cue_smoke" in out:
        out["delay.flames_minus_smoke"] = out["delay.cue_flames"] - out["delay.cue_smoke"]
    return out


# ---------------------------------------------------------------------- suite


def run_suite(
    tables: dict[str, pl.DataFrame],
    cfg: Config,
    *,
    reps: int | None = None,
    seed: int | None = None,
) -> SuiteResult:
    reps = cfg.truth.bootstrap_reps if reps is None else reps
    seed = cfg.seed if seed is None else seed
    designs = _designs(tables, cfg)
    universe = np.unique(tables["respondents"]["id"].to_numpy())
    idx = {k: ClusterIndex(d.ids, universe) for k, d in designs.items()}
    full = {k: _fit(d) for k, d in designs.items()}
    point = _stats(full)

    def stat(picks: np.ndarray) -> dict[str, float]:
        return _stats(
            {k: _fit(d, idx[k].rows_for(picks), start=full[k].coef) for k, d in designs.items()}
        )

    draws = bootstrap(stat, len(universe), reps, seed)
    level = cfg.truth.ci_level
    facts: dict[str, FactResult] = {f: FactResult(f, "n/a") for f in STYLIZED_FACTS}
    for fact, model, coef, sign in CHECKS:
        key = f"{model}.{coef}"
        if key not in point or key not in draws:
            facts[fact].checks.append(Check(fact, model, coef, sign, None, None, None, "n/a"))
            continue
        lo, hi = percentile_ci(draws[key], level)
        ok = (lo > 0) if sign > 0 else (hi < 0)
        facts[fact].checks.append(
            Check(fact, model, coef, sign, point[key], lo, hi, "pass" if ok else "fail")
        )
    for fr in facts.values():
        testable = [c for c in fr.checks if c.status != "n/a"]
        if testable:
            fr.status = "pass" if all(c.status == "pass" for c in testable) else "fail"
    return SuiteResult(facts, len(universe), reps)
