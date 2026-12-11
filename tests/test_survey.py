"""The premium question, survey weights, and the path from a survey folder to a score."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from gye_abm.agents.actions import Action, DecisionKind
from gye_abm.backends import BehavioralBackend, RuleBackend, make_backend
from gye_abm.backends.behavioral_models import fit_models
from gye_abm.config import Config, load_config
from gye_abm.metrics.recovery import distribution_match
from gye_abm.model import GYEModel
from gye_abm.render import features as F
from gye_abm.survey import (
    check_held_out,
    context_mismatches,
    design_from_survey,
    fit_on_survey,
    read_survey,
    score_on_survey,
    split_survey,
    survey_limits,
)
from gye_abm.truth.bridge import answer_with_backend
from gye_abm.truth.data import SurveyData
from gye_abm.truth.facts import run_suite
from gye_abm.truth.model import TruthModel, generate
from gye_abm.truth.schema import SurveyValidationError

from .conftest import small_config

KEY = ["id", "year", "action"]


def _cfg(n: int, *extra: str) -> Config:
    return load_config(
        overrides=[f"truth.n_respondents={n}", "truth.premium_question=true", *extra]
    )


@pytest.fixture(scope="module")
def cfg() -> Config:
    return _cfg(1000)


@pytest.fixture(scope="module")
def data(cfg: Config) -> SurveyData:
    return generate(cfg)[1]


def _write_csv(d: dict[str, pl.DataFrame], out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    for name, df in d.items():
        df.write_csv(out / f"{name}.csv")
    return out


# ------------------------------------------------------------- premium question


def test_premium_question_changes_nothing_else_that_was_asked(
    cfg: Config, data: SurveyData
) -> None:
    plain_cfg = load_config(overrides=["truth.n_respondents=1000"])
    plain = generate(plain_cfg)[1]
    assert plain.respondents.equals(data.respondents)
    assert plain.vignettes.equals(data.vignettes)
    assert "premium_saving_usd" not in plain.mitigation.columns
    a, b = TruthModel(plain_cfg).coef, TruthModel(cfg).coef
    assert a == b


def test_savings_are_offered_only_where_an_insurer_would_pay(data: SurveyData) -> None:
    m = data.mitigation.filter(pl.col("premium_saving_usd") > 0).join(data.respondents, on="id")
    assert m.height > 100
    assert set(m["action"].unique()) == {"ds_basic", "ds_full"}
    assert set(m["tenure"].unique()) == {"own", "second_home"}
    assert m["insured"].all()
    # never to a home that already has defensible space: it is then offered no ds_basic
    had = data.mitigation.group_by("id", "year").agg((pl.col("action") == "ds_basic").any())
    assert m.join(had, on=["id", "year"], suffix="_offered")["action_offered"].all()


def test_model_responds_to_the_discount_only_if_asked(cfg: Config, data: SurveyData) -> None:
    income = list(cfg.costs.income_by_band)
    asked = fit_models(data.tables, income, gbt=False)
    without = {
        **data.tables,
        "mitigation_actions": data.mitigation.drop("premium_saving_usd"),
    }
    blind = fit_models(without, income, gbt=False)
    assert F.blind_spots(asked.mit.features) == []
    assert F.blind_spots(blind.mit.features) == ["insurance discounts"]
    est, se = asked.mit.get("taken", "premium_saving")
    assert est > 1.96 * se

    def homes_with_ds(models: object, discount: float) -> float:
        c = small_config(f"policy.insurance.discount={discount}", "time.years=4", "seed=3")
        rules = RuleBackend(c.backend.rules, smoke_radius=c.event.smoke_radius)
        m = GYEModel(c, backend=BehavioralBackend(models, fallback=rules))  # type: ignore[arg-type]
        m.run()
        return float(m.recorder.summary()["ds_share_mean_homeowner"])

    assert homes_with_ds(blind, 0.3) == homes_with_ds(blind, 0.0)
    assert homes_with_ds(asked, 0.3) > homes_with_ds(asked, 0.0)


def test_models_from_the_previous_renderer_still_load() -> None:
    """v1 was v2 without its last mitigation feature, so v1 models mean the same thing."""
    assert F.MIT_FEATURES[-1] == "premium_saving"
    text = "|".join(
        ["features-v1", *F.MIT_FEATURES[:-1], "#", *F.EVENT_FEATURES, "#", *F.EVENT_ALTS]
    )
    v1 = hashlib.sha256(text.encode()).hexdigest()[:12]
    assert v1 in F.COMPATIBLE_FINGERPRINTS


# --------------------------------------------------------------- survey weights


def test_a_weight_of_three_equals_three_such_people(cfg: Config, data: SurveyData) -> None:
    r = data.respondents
    rent = pl.col("tenure") == "rent"
    weighted = {
        **data.tables,
        "respondents": r.with_columns(pl.when(rent).then(3.0).otherwise(1.0).alias("weight")),
    }
    ids = r.filter(rent).select("id")
    tripled = {
        k: pl.concat(
            [v]
            + [
                v.join(ids, on="id", how="semi").with_columns(pl.col("id") + j * 10**6)
                for j in (1, 2)
            ]
        )
        for k, v in data.tables.items()
    }
    income = list(cfg.costs.income_by_band)
    w, t, plain = (fit_models(x, income, gbt=False) for x in (weighted, tripled, data.tables))
    # within a small part of a standard error (the ridge penalty sees a different n)
    assert np.all(np.abs(w.mit.coef - t.mit.coef) < 0.1 * w.mit.se)
    assert np.all(np.abs(w.event.coef - t.event.coef) <= 0.1 * w.event.se + 0.005)
    assert np.allclose(w.delay.coef, t.delay.coef, atol=1e-6)
    assert np.abs(w.event.coef - plain.event.coef).max() > 0.05  # and weights do matter
    a, b = (run_suite(x, cfg, reps=2).to_frame()["estimate"] for x in (weighted, tripled))
    assert np.allclose(a.to_numpy(), b.to_numpy(), atol=0.02)
    d = distribution_match(weighted, tripled).filter(pl.col("group") == "all")
    assert d["value"].max() < 1e-9  # type: ignore[operator]
    d = distribution_match(weighted, data.tables).filter(pl.col("group") == "all")
    assert d["value"].max() > 1e-6  # type: ignore[operator]


def test_weights_have_no_scale(cfg: Config, data: SurveyData) -> None:
    g = np.random.default_rng(0).uniform(0.5, 2, data.respondents.height)
    income = list(cfg.costs.income_by_band)
    a, b = (
        fit_models(
            {**data.tables, "respondents": data.respondents.with_columns(pl.Series("weight", x))},
            income,
            gbt=False,
        )
        for x in (g, g * 4000)
    )
    assert np.allclose(a.event.coef, b.event.coef, atol=1e-6)


# --------------------------------------------------------------- survey folders


def test_backends_are_asked_exactly_what_the_people_were(cfg: Config, data: SurveyData) -> None:
    """Same people, years, options and quoted prices, whatever the homes looked like."""
    design = design_from_survey(data, cfg)
    ans = answer_with_backend(
        make_backend(load_config(overrides=["backend.name=random"])), design, cfg
    )
    cols = [*KEY, *F.OPTIONAL_MIT]
    assert ans.mitigation.select(cols).sort(KEY).equals(data.mitigation.select(cols).sort(KEY))
    q = ["id", "vignette_id", "warning_level", "cues", "neighbors_left_pct"]
    assert ans.vignettes.select(q).equals(data.vignettes.select(q))
    assert ans.validate().ok


def test_homes_are_shown_in_their_real_state(cfg: Config, data: SurveyData) -> None:
    seen = []

    class Spy(RuleBackend):
        def decide_batch(self, obs, masks, rng):  # type: ignore[no-untyped-def]
            seen.extend(o for o in obs if o.kind is DecisionKind.MITIGATION)
            return super().decide_batch(obs, masks, rng)

    answer_with_backend(
        Spy(cfg.backend.rules, smoke_radius=cfg.event.smoke_radius),
        design_from_survey(data, cfg),
        cfg,
    )
    owners = data.respondents.filter(pl.col("tenure") == "own")["id"].to_list()
    level = {"ds_basic": 1, "ds_full": 2}
    took = data.mitigation.filter(pl.col("taken") & pl.col("action").is_in(list(level)))
    checked = 0
    for o in seen:
        if o.agent_id not in set(owners):
            continue
        past = took.filter((pl.col("id") == o.agent_id) & (pl.col("year") < o.year))["action"]
        assert o.ds_level == max((level[a] for a in past), default=0)
        checked += o.ds_level > 0
    assert checked > 50


def test_the_survey_premium_cut_reaches_the_backend(cfg: Config, data: SurveyData) -> None:
    """Feature parity on real survey rows: what was fitted is what the backend sees."""
    obs = {}

    class Spy(RuleBackend):
        def decide_batch(self, o, masks, rng):  # type: ignore[no-untyped-def]
            obs.update({(x.agent_id, x.year): x for x in o if x.kind is DecisionKind.MITIGATION})
            return super().decide_batch(o, masks, rng)

    answer_with_backend(
        Spy(cfg.backend.rules, smoke_radius=cfg.event.smoke_radius),
        design_from_survey(data, cfg),
        cfg,
    )
    X, _, ids, acts, years = F.mitigation_from_survey(data.tables, cfg.costs.income_by_band)
    j = F.MIT_FEATURES.index("cost_share_x_subsidy")
    n = 0
    for x, i, a, y in zip(X, ids, acts, years, strict=True):
        if a == "go_bag":  # the survey quotes a subsidy on it; the simulation never pays one
            continue
        got = F.mitigation_from_obs(obs[(i, y)], [Action(a)])[0]
        if a == "ask_landlord":
            got[j] = x[j]
        assert np.allclose(got, x), (i, y, a)
        n += x[-1] > 0
    assert n > 100


def _messy(tmp: Path, n: int = 260) -> Path:
    """A small town survey: no visitors, yes/no and 0/1 answers, calendar years, gaps where a
    question does not apply, no costs, no premiums, no weights."""
    d = generate(load_config(overrides=[f"truth.n_respondents={n}", "seed=5"]))[1]
    r = d.respondents.filter(pl.col("tenure") != "visitor")
    yes = pl.Series(["yes" if x else "No" for x in r["insured"]])
    r = r.with_columns(
        yes.alias("insured"),
        pl.col("prior_fire_exp").cast(pl.Int64),
        pl.col("income_band").cast(pl.Float64),
        (pl.col("id") * 7 + 100_000).alias("id"),
    ).drop("has_vehicle")
    m = d.mitigation.drop("cost_usd").with_columns(
        pl.col("year") + 2022, (pl.col("id") * 7 + 100_000).alias("id")
    )
    v = d.vignettes.with_columns((pl.col("id") * 7 + 100_000).alias("id"))
    v = v.join(r.select("id"), on="id", how="semi").with_columns(
        pl.when(pl.col("choice").is_in(["wait_and_see", "prepare"]))
        .then(pl.col("stated_delay_min").cast(pl.String))
        .otherwise(pl.lit("NA"))
        .alias("stated_delay_min")
    )
    return _write_csv({"respondents": r, "mitigation_actions": m, "vignettes": v}, tmp / "town")


def test_a_small_messy_survey_goes_all_the_way(tmp_path: Path) -> None:
    folder = _messy(tmp_path)
    data = read_survey(folder)
    assert data.respondents["insured"].dtype == pl.Boolean
    assert data.respondents["income_band"].dtype == pl.Int64
    limits = " ".join(survey_limits(data))
    for words in ("insurance discounts", "subsidies", "cost", "visitors", "weights"):
        assert words in limits

    cfg = load_config(overrides=["seed=0"])
    out = tmp_path / "model"
    models = fit_on_survey(data, cfg, out=out)
    assert np.isfinite(models.mit.coef).all() and np.isfinite(models.event.coef).all()
    assert str(models.meta["source"]) == "survey: town"
    over = ["backend.name=behavioral", f"backend.behavioral.model_dir={out}"]
    be = {
        v: make_backend(load_config(overrides=[*over, f"backend.behavioral.variant={v}"]))
        for v in ("mnl", "gbt")
    }
    s = score_on_survey(
        data,
        cfg,
        {**be, "random": make_backend(load_config(overrides=["backend.name=random"]))},
        reps=3,
    )
    m = {(r["source"], r["metric"]): r["value"] for r in s.metrics.iter_rows(named=True)}
    assert np.isfinite(list(m.values())).all()
    assert m["mnl", "event_logloss"] < m["shares_only", "event_logloss"]
    assert m["mnl", "jsd_event_choice"] < m["random", "jsd_event_choice"]

    sim = GYEModel(small_config("time.years=2", *over))
    sim.run()
    info = sim.backend.info()
    assert info["trained_on"]["source"] == "survey: town"
    assert "insurance discounts" in info["mitigation_cannot_respond_to"]


def test_a_model_is_not_scored_on_people_it_saw(tmp_path: Path, data: SurveyData) -> None:
    cfg = load_config(overrides=["seed=0"])
    models = fit_on_survey(data, cfg, gbt=False)
    check_held_out(models, data, cfg)
    with pytest.raises(ValueError, match="held-out"):
        check_held_out(models, data, load_config(overrides=["seed=1"]))
    a, b = split_survey(data, cfg)
    assert not a & b and len(a | b) == data.respondents.height


def test_unusable_surveys_are_refused_with_the_reason(tmp_path: Path, data: SurveyData) -> None:
    def refuse(match: str, **tables: pl.DataFrame) -> None:
        d = _write_csv({**data.tables, **tables}, tmp_path / "bad")
        with pytest.raises(SurveyValidationError, match=match):
            read_survey(d)

    m, r, v = data.mitigation, data.respondents, data.vignettes
    refuse("did not take", mitigation_actions=m.filter(pl.col("taken")))
    gap = pl.when(pl.col("year") == 1).then(pl.col("premium_saving_usd"))
    refuse("missing in", mitigation_actions=m.with_columns(gap.alias("premium_saving_usd")))
    half = pl.when(pl.col("id") % 2 == 0).then(1.0).alias("weight")
    refuse("all or none", respondents=r.with_columns(half))
    refuse("stated_delay_min", vignettes=v.drop("stated_delay_min"))
    refuse("income_band", respondents=r.with_columns(pl.col("income_band") + 0.5))
    refuse("insured", respondents=r.with_columns(pl.lit("maybe").alias("insured")))
    with pytest.raises(FileNotFoundError):
        read_survey(tmp_path / "nowhere")


def test_quotes_the_simulation_cannot_show_are_reported(data: SurveyData) -> None:
    assert context_mismatches(data) == []
    m = data.mitigation.with_columns(
        pl.when(pl.col("action") == "harden")
        .then(200.0)
        .otherwise(pl.col("premium_saving_usd"))
        .alias("premium_saving_usd")
    )
    notes = context_mismatches(SurveyData({**data.tables, "mitigation_actions": m}))
    assert any("other than defensible space" in n for n in notes)
