"""Use a survey folder instead of the synthetic truth: check it, fit on it, score on it.

A folder holds ``respondents``, ``mitigation_actions`` and ``vignettes`` (and optionally
``insurance_choices`` and ``moving_choices``) as CSV or Parquet, in the schema of
:mod:`gye_abm.truth.schema` (see ``docs/survey.md``).

* :func:`read_survey`    load, tidy types, validate; stops on anything unusable
* :func:`survey_limits`  what this survey cannot teach a model, in plain words
* :func:`alert_reach`    how many people official warnings reached, as a config setting
* :func:`fit_on_survey`  fit the behavioral backend on the fit split only
* :func:`score_on_survey` every backend answers the held-out respondents' own questions

Nobody knows the true effects behind a real survey, so unlike the synthetic axis there
are no "known signs". Backends are compared with what the held-out people answered, and
those people with the rest of the sample, which shows how close a perfect model could get.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from gye_abm.agents.actions import Action
from gye_abm.agents.household import Attrs
from gye_abm.backends.base import BaseBackend
from gye_abm.backends.behavioral import BehavioralBackend
from gye_abm.backends.behavioral_models import BehavioralModels, fit_models
from gye_abm.backends.fit_truth import data_hash
from gye_abm.config import STYLIZED_FACTS, Config
from gye_abm.metrics.recovery import distribution_match, effect_agreement
from gye_abm.policy.levers import SUBSIDISED
from gye_abm.render.features import (
    EVENT_ALTS,
    OPTIONAL_MIT,
    blind_spots,
    event_from_survey,
    row_weights,
    usable_mit_features,
)
from gye_abm.render.yearly import (
    INSURANCE_TABLE,
    MOVING_TABLE,
    insurance_from_survey,
    moving_from_survey,
)
from gye_abm.truth.bridge import answer_with_backend
from gye_abm.truth.data import Asked, Respondent, SurveyData, SurveyDesign, split_ids
from gye_abm.truth.facts import run_suite
from gye_abm.truth.schema import (
    OPTIONAL_TABLES,
    REQUIRED_TABLES,
    TENURE_TO_TYPE,
    TENURES,
    WAIT_CHOICES,
    SurveyValidationError,
    load_survey,
)
from gye_abm.world.warnings import per_level_reach

MIN_GROUP = 30  # fewer respondents than this and a group's behavior is mostly noise
MIN_RESPONDENTS = 50
# Any one event choice made less often than this is too rare to model well
MIN_CHOICES = 10

TENURE_WORDS = {
    "own": "homeowners",
    "rent": "renters",
    "second_home": "second-home owners",
    "visitor": "visitors",
}
ACTION_WORDS = {
    "ds_basic": "basic defensible space",
    "ds_full": "full defensible space",
    "harden": "home hardening",
    "ask_landlord": "asking the landlord",
    "go_bag": "a go bag",
}


# -------------------------------------------------------------------- loading


def read_survey(directory: Path) -> SurveyData:
    """Load and validate a folder. Raises :class:`SurveyValidationError` with every
    problem that would make a fit wrong or impossible."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"no survey folder at {directory}")
    tables = load_survey(directory)
    tables = {k: tables[k] for k in (*REQUIRED_TABLES, *OPTIONAL_TABLES) if k in tables}
    errors = _unusable(tables)
    if errors:
        raise SurveyValidationError("this survey cannot be used:\n  " + "\n  ".join(errors))
    return SurveyData(tables, meta={"source": "survey", "name": directory.resolve().name})


def _unusable(t: dict[str, pl.DataFrame]) -> list[str]:
    resp, m, v = (t[k] for k in REQUIRED_TABLES)
    out = []
    if resp.height < MIN_RESPONDENTS:
        out.append(f"only {resp.height} respondents; at least {MIN_RESPONDENTS} are needed")
    for name, df in (("mitigation_actions", m), ("vignettes", v)):
        if not df.height:
            out.append(f"{name} has no rows")
    if out:
        return out
    if m["taken"].n_unique() < 2:
        out.append(
            "mitigation_actions: 'taken' is the same in every row. Each option a person was "
            "asked about needs a row, with taken = false for those they did not take."
        )
    for c in OPTIONAL_MIT:
        if c in m.columns and 0 < m[c].null_count() < m.height:
            out.append(
                f"mitigation_actions: {c!r} is missing in {m[c].null_count()} of {m.height} rows. "
                "Fill it in (0 where it truly is zero), drop those rows, or drop the column."
            )
    if "weight" in resp.columns and 0 < resp["weight"].null_count() < resp.height:
        out.append("respondents: 'weight' is missing for some people; give all or none")
    for name, col in ((INSURANCE_TABLE, "buy"), (MOVING_TABLE, "move")):
        if name in t and (n_yes := t[name][col].sum()) in (0, t[name].height):
            out.append(
                f"{name}: {col!r} is {'yes' if n_yes else 'no'} in every row, or it is empty"
            )
    n = 0
    if "stated_delay_min" in v.columns:
        n = v.filter(
            pl.col("choice").is_in(list(WAIT_CHOICES)) & (pl.col("stated_delay_min") > 0)
        ).height
    if n < MIN_GROUP:
        out.append(
            f"vignettes: only {n} answers say how long someone who waits or prepares would take "
            f"to leave ('stated_delay_min' above 0); at least {MIN_GROUP} are needed"
        )
    return out


# ---------------------------------------------------------------------- limits


def survey_limits(data: SurveyData, everyone: SurveyData | None = None) -> list[str]:
    """What a model fitted to this survey cannot know. Empty = it covers everything.
    ``everyone``: the whole survey, when ``data`` is only the part fitted to. Alert reach is
    measured on all of it, because no backend is scored on it."""
    resp, m, v = data.respondents, data.mitigation, data.vignettes
    out = [
        f"No usable question about {x}: mitigation in the simulation will not respond to it."
        for x in blind_spots(usable_mit_features(data.tables))
    ]
    n = dict(resp.group_by("tenure").len().iter_rows())
    for t in TENURES:
        if not n.get(t):
            out.append(
                f"No {TENURE_WORDS[t]} answered: in the simulation they will act like "
                "homeowners with the same traits."
            )
        elif n[t] < MIN_GROUP:
            out.append(f"Only {n[t]} {TENURE_WORDS[t]} answered: their behavior is mostly noise.")
    asked = set(m["action"].unique().to_list())
    for a, words in ACTION_WORDS.items():
        if a not in asked:
            other = "" if a == "go_bag" else " It will be treated like a go bag."
            out.append(f"Nobody was asked about {words}, so its appeal is a guess.{other}")
    for col, levels, words in (
        ("warning_level", ("ready", "set", "go"), "warning"),
        ("cues", ("smoke", "flames"), "cue"),
    ):
        shown = set(v[col].unique().to_list())
        out += [
            f"No scenario had the {words} '{x}': the model will not react to it."
            for x in levels
            if x not in shown
        ]
    if v["neighbors_left_pct"].n_unique() < 2:
        out.append("Every scenario had the same share of neighbors leaving: no social effect.")
    picks = dict(v.group_by("choice").len().iter_rows())
    for a in EVENT_ALTS:
        if picks.get(str(a), 0) < MIN_CHOICES:
            out.append(
                f"'{a}' was chosen {picks.get(str(a), 0)} times: too rarely to learn who does it."
            )
    if not v.filter(pl.col("choice").is_in(list(WAIT_CHOICES)))["id"].n_unique() >= MIN_GROUP:
        out.append("Few people chose to wait or prepare: how long people wait is mostly noise.")
    out += _yearly_limits(data, everyone or data)
    if "weight" not in resp.columns or resp["weight"].null_count() == resp.height:
        out.append("No survey weights: results describe the people who answered, as they are.")
    else:
        w = resp["weight"].to_numpy().astype(float)
        eff = float(w.sum() ** 2 / np.sum(w * w))
        if eff < 0.5 * len(w):
            out.append(
                f"Weights are very uneven: {len(w)} respondents carry the information of "
                f"about {eff:.0f}."
            )
    return out


def _yearly_limits(data: SurveyData, everyone: SurveyData) -> list[str]:
    out = []
    words = {INSURANCE_TABLE: "buying insurance", MOVING_TABLE: "moving away"}
    for name, what in words.items():
        if name not in data.tables:
            out.append(f"No question about {what}: the rule backend's guess decides it.")
        elif (n := data.tables[name]["id"].n_unique()) < MIN_GROUP:
            out.append(f"Only {n} people were asked about {what}: the answer is mostly noise.")
    ins, mov = data.tables.get(INSURANCE_TABLE), data.tables.get(MOVING_TABLE)
    if ins is not None and ins["premium_usd"].n_unique() < 2:
        out.append("Everyone was quoted the same premium: buying will not respond to the price.")
    if mov is not None:
        for s, what in (("fire_nearby", "a fire nearby"), ("home_lost", "losing the home")):
            if not (mov["situation"] == s).any():
                out.append(f"Nobody was asked about moving after {what}: it will have no effect.")
    reach = alert_reach(everyone)
    for t in TENURES:
        n_t = dict(reach.select("tenure", "n").iter_rows()).get(t, 0)
        if n_t < MIN_GROUP:
            out.append(
                f"Whether warnings reached {TENURE_WORDS[t]}: {n_t or 'no'} answers. "
                f"warnings.reach.{TENURE_TO_TYPE[t]} stays a placeholder."
            )
    return out


def alert_reach(data: SurveyData) -> pl.DataFrame:
    """Share of each group that the last official warning reached, among those who were in a
    warned area: tenure, n, reach, and a 95% Wilson interval. With weights, the interval
    uses the effective number of people."""
    r = data.respondents
    schema = {"tenure": pl.String, "n": pl.Int64, "reach": pl.Float64, "lo": pl.Float64}
    if "alert_reached" not in r.columns:
        return pl.DataFrame(schema={**schema, "hi": pl.Float64})
    w = row_weights(r, r["id"].to_numpy())
    r = r.with_columns(pl.Series("sw", np.ones(r.height) if w is None else w))
    rows = []
    for t in TENURES:
        x = r.filter((pl.col("tenure") == t) & pl.col("alert_reached").is_not_null())
        if not x.height:
            continue
        sw = x["sw"].to_numpy()
        p = float(np.average(x["alert_reached"].to_numpy().astype(float), weights=sw))
        n, z = float(sw.sum() ** 2 / np.sum(sw * sw)), 1.959964
        mid = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        rows.append((t, x.height, p, float(mid - half), float(mid + half)))
    return pl.DataFrame(rows, schema={**schema, "hi": pl.Float64}, orient="row")


def reach_overrides(data: SurveyData) -> list[str]:
    """``alert_reach`` as ``-o`` settings, for the groups with enough answers. Never applied
    automatically: it describes the place, so it should hold for every backend compared.

    The survey measures who got *any* warning; the setting is the chance of getting each of
    three levels, so the share is converted, assuming all three were issued."""
    return [
        f"warnings.reach.{TENURE_TO_TYPE[r['tenure']]}={per_level_reach(r['reach']):.3f}"
        for r in alert_reach(data).iter_rows(named=True)
        if r["n"] >= MIN_GROUP
    ]


def context_mismatches(data: SurveyData) -> list[str]:
    """Where the survey quoted something the simulation's observation cannot express, so
    backends are shown a simplified version. Fitting uses the survey's own numbers."""
    m = data.mitigation
    out = []
    for c, acts, what in (
        ("neighbors_mitigated_pct", None, "the largest"),
        ("subsidy_pct", SUBSIDISED, "the largest"),
        ("premium_saving_usd", (Action.DS_BASIC, Action.DS_FULL), "the largest"),
    ):
        if c not in m.columns or m[c].null_count():
            continue
        x = m if acts is None else m.filter(pl.col("action").is_in([str(a) for a in acts]))
        k = x.group_by("id", "year").agg(pl.col(c).n_unique().alias("n")).filter(pl.col("n") > 1)
        if k.height:
            out.append(
                f"{c} differs between the options one person saw in one year ({k.height} "
                f"person-years). Backends are shown {what}."
            )
    if "premium_saving_usd" in m.columns and not m["premium_saving_usd"].null_count():
        s = m.filter(pl.col("premium_saving_usd") > 0)
        odd = s.filter(~pl.col("action").is_in(["ds_basic", "ds_full"])).height
        if odd:
            out.append(
                f"{odd} rows offer a premium cut for something other than defensible space; "
                "the simulation's insurer rewards only defensible space."
            )
        people = data.respondents.select("id", "tenure", "insured")
        bad = s.join(people, on="id").filter(~pl.col("insured") | (pl.col("tenure") == "rent"))
        if bad.height:
            out.append(
                f"{bad.height} rows offer a premium cut to renters or uninsured people; "
                "in the simulation they get none."
            )
    return out


# ---------------------------------------------------------------------- design


def _respondent(row: dict[str, Any], cfg: Config) -> Respondent:
    """A survey row as a simulation profile. What surveys don't ask gets the population
    average from the config; the behavioral model uses none of those fields."""
    spec = cfg.pop_spec
    t = row["tenure"]
    visitor = t == "visitor"
    a = Attrs(
        years_in_area=float(row["years_in_area"]),
        prior_fire_exp=bool(row["prior_fire_exp"]),
        income_band=int(row["income_band"]),
        hh_size=int(row["hh_size"]),
        mobility_limit=bool(row["mobility_limit"]),
        risk_perception=float(row["risk_perception_1to5"]),
        has_vehicle=True if row.get("has_vehicle") is None else bool(row["has_vehicle"]),
    )
    if visitor:
        a.group_size = a.hh_size
        a.familiarity = row.get("familiarity_1to5")
        a.stay_days = 0.5 + spec.tourist.stay_days_mean
        a.lodging_type = "lodging"
    elif t == "rent":
        a.lease_years = 0.25 + spec.renter_extra.lease_years_mean
        a.seasonal = False
    elif t == "second_home":
        x = spec.second_home_extra
        a.share_present = x.share_present_alpha / (x.share_present_alpha + x.share_present_beta)
        a.property_manager = x.property_manager_p >= 0.5
    w = row.get("weight")
    return Respondent(
        int(row["id"]),
        t,
        TENURE_TO_TYPE[t],
        a,
        bool(row["insured"]),
        None if w is None else float(w),
    )


def design_from_survey(data: SurveyData, cfg: Config) -> SurveyDesign:
    """The questions this survey put to its respondents, without their answers, so any
    backend can be asked the same ones.

    A home's state each year is read from the options offered: no ``ds_basic`` row for a
    group that is otherwise asked about it means the home already had it.
    """
    m, v = data.mitigation, data.vignettes
    tenure = dict(data.respondents.select("id", "tenure").iter_rows())
    people = [_respondent(r, cfg) for r in data.respondents.iter_rows(named=True)]
    quoted_cols = [c for c in OPTIONAL_MIT if c in m.columns and not m[c].null_count()]

    offered: dict[tuple[int, int], dict[str, dict[str, float]]] = {}
    ever: dict[str, set[str]] = {t: set() for t in TENURES}
    for r in m.iter_rows(named=True):
        key = (int(r["id"]), int(r["year"]))
        offered.setdefault(key, {})[r["action"]] = {c: float(r[c]) for c in quoted_cols}
        ever[tenure[r["id"]]].add(r["action"])

    asked: dict[tuple[int, int], Asked] = {}
    ctx: list[dict[str, Any]] = []
    for (rid, year), q in sorted(offered.items()):
        group = ever[tenure[rid]]

        def done(action: str, q: dict[str, Any] = q, group: set[str] = group) -> bool:
            return action in group and action not in q

        if tenure[rid] == "rent":
            ds = int(done("ask_landlord"))
        elif "ds_basic" in q:
            ds = 0
        elif "ds_full" in q:
            ds = int(done("ds_basic"))
        else:
            ds = 2 if done("ds_full") else int(done("ds_basic"))
        asked[(rid, year)] = Asked(ds, done("harden"), done("go_bag"), q)
        subsidised = [x for a, x in q.items() if a in {str(s) for s in SUBSIDISED}]
        ctx.append(
            {
                "id": rid,
                "year": year,
                "neighbors_mitigated_pct": max(
                    x.get("neighbors_mitigated_pct", 0.0) for x in q.values()
                ),
                "subsidy_pct": max((x.get("subsidy_pct", 0.0) for x in subsidised), default=0.0),
            }
        )
    return SurveyDesign(
        seed=cfg.seed,
        respondents=people,
        mitigation_contexts=pl.DataFrame(ctx),
        vignette_designs=v.select(
            "id", "vignette_id", "warning_level", "cues", "neighbors_left_pct"
        ),
        landlord_u={},
        asked=asked,
    )


# ------------------------------------------------------------------------ fit


def split_survey(data: SurveyData, cfg: Config) -> tuple[set[int], set[int]]:
    """(fit ids, held-out ids), fixed by the seed. Whole people, never single answers."""
    return split_ids(data.respondents["id"].to_list(), cfg.truth.test_share, cfg.seed)


def fit_on_survey(
    data: SurveyData, cfg: Config, *, gbt: bool = True, out: Path | None = None
) -> BehavioralModels:
    fit_ids, test_ids = split_survey(data, cfg)
    train = data.subset(fit_ids)
    models = fit_models(
        train.tables,
        list(cfg.costs.income_by_band),
        seed=cfg.seed,
        gbt=gbt,
        meta={
            "source": f"survey: {data.meta.get('name', 'unnamed')}",
            "split": {
                "seed": cfg.seed,
                "test_share": cfg.truth.test_share,
                "n_fit": len(fit_ids),
                "n_test": len(test_ids),
            },
            "income_by_band": list(cfg.costs.income_by_band),
            "limits": survey_limits(train, data),
            "alert_reach": alert_reach(data).to_dicts(),
            "train_data_hash": data_hash(train),
        },
    )
    if out is not None:
        models.save(out)
    return models


def check_held_out(models: BehavioralModels, data: SurveyData, cfg: Config) -> None:
    """Refuse to score a model on people it may have been fitted to."""
    fit_ids, _ = split_survey(data, cfg)
    if models.meta.get("train_data_hash") != data_hash(data.subset(fit_ids)):
        raise ValueError(
            f"this model ({models.meta.get('source')}) was not fitted to the fit half of this "
            "survey with this seed, so its score would not be a held-out one. Refit it."
        )


# ---------------------------------------------------------------------- score


@dataclass
class SurveyScores:
    metrics: pl.DataFrame  # source, metric, value
    facts: pl.DataFrame  # source, fact, status (and every check)
    effects: pl.DataFrame  # source, effect, people, se, backend, same_sign
    n_fit: int
    n_test: int


def _hit_rates(answers: SurveyData, people: SurveyData) -> dict[str, float]:
    """Share of answers that equal that person's own, weighted. One sampled answer per
    question, so even a perfect model stays well below 1: compare with other rows."""
    w = row_weights(people.respondents, people.respondents["id"].to_numpy())
    wt = people.respondents.select(
        "id", (pl.lit(1.0) if w is None else pl.Series("sw", w)).alias("sw")
    )
    out = {}
    for name, key, col, tab in (
        ("same_event_choice", ["id", "vignette_id"], "choice", "vignettes"),
        ("same_mitigation_answer", ["id", "year", "action"], "taken", "mitigation_actions"),
    ):
        j = (
            people.tables[tab]
            .select(*key, col)
            .join(answers.tables[tab].select(*key, pl.col(col).alias("b")), on=key)
            .join(wt, on="id")
        )
        same = (j[col] == j["b"]).to_numpy().astype(float)
        out[name] = float(np.average(same, weights=j["sw"].to_numpy()))
    return out


def _event_logloss(utilities: Callable[[np.ndarray], np.ndarray], people: SurveyData) -> float:
    """Average surprise (nats) at the held-out choices; lower is better."""
    X, y, avail, _, ids, _ = event_from_survey(people.tables)
    V = np.where(avail, np.maximum(utilities(X), -30.0), -np.inf)
    V = V - V.max(axis=1, keepdims=True)
    logp = V[np.arange(len(y)), y] - np.log(np.exp(V).sum(axis=1))
    return float(-np.average(logp, weights=row_weights(people.respondents, ids)))


def _yes_no_logloss(m: BehavioralModels, train: SurveyData, test: SurveyData, cfg: Config) -> Any:
    """Held-out surprise for the two optional questions, for the model and for "everyone
    answers like the average": {metric: (model, average)}."""
    income = list(cfg.costs.income_by_band)
    out = {}
    for name, table, model in (
        ("insurance_logloss", INSURANCE_TABLE, m.insurance),
        ("moving_logloss", MOVING_TABLE, m.moving),
    ):
        if model is None or not test.tables[table].height:
            continue

        def ask(d: SurveyData, table: str = table) -> Any:
            if table == INSURANCE_TABLE:
                return insurance_from_survey(d.tables, income, keep=True)
            return moving_from_survey(d.tables, keep=True)

        X, y, ids, names = ask(test)
        w = row_weights(test.respondents, ids)
        V = model.utilities(X[:, [names.index(f) for f in model.features]])[:, 1]
        _, y0, ids0, _ = ask(train)
        p0 = float(np.average(y0, weights=row_weights(train.respondents, ids0)))
        base = np.where(y == 1, p0, 1 - p0)
        out[name] = (
            float(np.average(np.logaddexp(0.0, np.where(y == 1, -V, V)), weights=w)),
            float(-np.average(np.log(np.maximum(base, 1e-12)), weights=w)),
        )
    return out


def _share_utilities(train: SurveyData) -> Callable[[np.ndarray], np.ndarray]:
    """The simplest model: how often each choice was made, whatever the situation."""
    _, y, _, _, ids, _ = event_from_survey(train.tables)
    w = row_weights(train.respondents, ids)
    n = np.bincount(y, weights=w, minlength=len(EVENT_ALTS)) + 0.5
    u = np.log(n / n.sum())
    return lambda X: np.tile(u, (len(X), 1))


def score_on_survey(
    data: SurveyData,
    cfg: Config,
    backends: dict[str, BaseBackend],
    *,
    reps: int | None = None,
) -> SurveyScores:
    """Every backend answers the held-out respondents' questions. The extra source
    ``people`` is the held-out answers themselves (facts) and, for the distances, the fit
    half: the gap that sampling alone leaves between two groups of real people.
    ``shares_only`` is the simplest model there is (how often each choice was made)."""
    fit_ids, test_ids = split_survey(data, cfg)
    train, test = data.subset(fit_ids), data.subset(test_ids)
    design = design_from_survey(data, cfg).subset(test_ids)
    income = list(cfg.costs.income_by_band)
    cap = cfg.truth.delay_probe_ticks * cfg.event.tick_minutes
    reference = fit_models(test.tables, income, gbt=False)

    metrics: list[dict[str, Any]] = []
    facts, effects = [], []

    def add(source: str, values: dict[str, float]) -> None:
        metrics.extend({"source": source, "metric": k, "value": v} for k, v in values.items())

    def distances(source: str, tables: dict[str, pl.DataFrame]) -> None:
        d = distribution_match(tables, test.tables, cap).filter(pl.col("group") == "all")
        add(source, {r["metric"]: float(r["value"]) for r in d.iter_rows(named=True)})

    def suite(source: str, tables: dict[str, pl.DataFrame]) -> None:
        s = run_suite(tables, cfg, reps=reps)
        facts.append(s.to_frame().with_columns(pl.lit(source).alias("source")))
        done = [f for f in STYLIZED_FACTS if s.status(f) != "n/a"]
        add(source, {"facts_pass": float(sum(s.status(f) == "pass" for f in done))})
        add(source, {"facts_testable": float(len(done))})

    suite("people", test.tables)
    distances("people", train.tables)
    yearly_done = False
    add("shares_only", {"event_logloss": _event_logloss(_share_utilities(train), test)})
    for name, be in backends.items():
        if isinstance(be, BehavioralBackend):
            check_held_out(be.models, data, cfg)
        ans = answer_with_backend(be, design, cfg)
        ans.validate().raise_if_failed()
        distances(name, ans.tables)
        add(name, _hit_rates(ans, test))
        suite(name, ans.tables)
        e = effect_agreement(fit_models(ans.tables, income, gbt=False), reference)
        effects.append(e.with_columns(pl.lit(name).alias("source")))
        clear = e.filter(pl.col("clear"))
        add(name, {"effects_same_sign": float(clear["same_sign"].sum())})
        add(name, {"effects_clear": float(clear.height)})
        if isinstance(be, BehavioralBackend):
            g = be.models.gbt
            util = (
                g.event_utilities
                if be.variant == "gbt" and g is not None
                else be.models.event.utilities
            )
            add(name, {"event_logloss": _event_logloss(util, test)})
            yn = _yes_no_logloss(be.models, train, test, cfg)
            add(name, {k: v for k, (v, _) in yn.items()})
            if not yearly_done:
                add("shares_only", {k: v for k, (_, v) in yn.items()})
                yearly_done = True
    return SurveyScores(
        pl.DataFrame(metrics),
        pl.concat(facts),
        pl.concat(effects) if effects else pl.DataFrame(),
        len(fit_ids),
        len(test_ids),
    )
