"""M4: truth model, survey schema, fact suite, planted errors and the bridge."""

from __future__ import annotations

import json

import polars as pl
import pytest

from gye_abm.backends import make_backend
from gye_abm.config import STYLIZED_FACTS, Config, load_config
from gye_abm.truth.bridge import answer_with_backend
from gye_abm.truth.data import SurveyData, make_design, split_ids
from gye_abm.truth.facts import run_suite
from gye_abm.truth.model import TruthModel, generate
from gye_abm.truth.planted import planted_error_check
from gye_abm.truth.schema import SCHEMA_PATH, json_schema, load_survey, validate_tables

FAST = ["truth.n_respondents=1500", "truth.bootstrap_reps=40"]


def truth_config(*overrides: str) -> Config:
    return load_config(overrides=[*FAST, *overrides])


@pytest.fixture(scope="module")
def cfg() -> Config:
    return truth_config()


@pytest.fixture(scope="module")
def data(cfg: Config) -> SurveyData:
    return generate(cfg)[1]


# ------------------------------------------------------------------ generation


def test_generation_is_deterministic(cfg: Config, data: SurveyData) -> None:
    again = generate(cfg)[1]
    for name, df in data.tables.items():
        assert df.equals(again.tables[name]), name


def test_different_seed_gives_different_data(cfg: Config, data: SurveyData) -> None:
    other = generate(cfg.model_copy(update={"seed": cfg.seed + 1}))[1]
    assert not data.vignettes.equals(other.vignettes)


def test_generated_data_validates(data: SurveyData) -> None:
    rep = data.validate()
    assert rep.ok, rep.errors[:5]
    assert rep.rows["respondents"] == 1500
    assert set(data.respondents["tenure"].unique()) == {"own", "rent", "second_home", "visitor"}


def test_written_data_reloads_and_validates(data: SurveyData, tmp_path) -> None:  # type: ignore[no-untyped-def]
    tables = load_survey(data.write(tmp_path))
    assert validate_tables(tables).ok
    assert tables["vignettes"].height == data.vignettes.height


def test_split_is_disjoint_and_complete() -> None:
    ids = list(range(1000))
    fit, test = split_ids(ids, 0.3, seed=7)
    assert not fit & test
    assert fit | test == set(ids)
    assert len(test) == 300
    assert split_ids(ids, 0.3, seed=7) == (fit, test)


def test_coefficients_vary_by_scenario_but_keep_sign(cfg: Config) -> None:
    a = TruthModel(cfg, seed=1).coef
    b = TruthModel(cfg, seed=2).coef
    assert a != b
    for group in a:
        for k, v in a[group].items():
            if k in ("person_sd", "noise_sd"):
                continue
            assert (v > 0) == (b[group][k] > 0), (group, k)


def test_fact_switches(cfg: Config) -> None:
    def coef(fact: str, state: str) -> float:
        facts = {**cfg.truth.facts, fact: state}
        c = cfg.model_copy(update={"truth": cfg.truth.model_copy(update={"facts": facts})})
        return TruthModel(c).coef["mitigation"]["renter"]

    on = coef("renters_mitigate_less", "on")
    assert on < 0
    assert coef("renters_mitigate_less", "off") == 0
    assert coef("renters_mitigate_less", "flipped") == -on


# ------------------------------------------------------------------ schema


def test_json_schema_file_in_sync() -> None:
    """Regenerate with `make schema` if this fails."""
    assert json.loads(SCHEMA_PATH.read_text()) == json.loads(json.dumps(json_schema()))


def _broken(data: SurveyData, table: str, df: pl.DataFrame) -> list[str]:
    return validate_tables({**data.tables, table: df}).errors


def test_validator_rejects_illegal_vignette_choice(data: SurveyData) -> None:
    v = data.vignettes
    tourist_ids = data.respondents.filter(pl.col("tenure") == "visitor")["id"]
    row = v.filter(pl.col("id").is_in(tourist_ids.implode())).head(1)
    bad = pl.concat(
        [
            v.filter(
                ~pl.col("vignette_id").eq(row["vignette_id"][0]) | ~pl.col("id").eq(row["id"][0])
            ),
            row.with_columns(pl.lit("defend").alias("choice")),
        ]
    )
    errs = _broken(data, "vignettes", bad)
    assert any("cannot choose 'defend'" in e for e in errs)


def test_validator_rejects_illegal_mitigation(data: SurveyData) -> None:
    m = data.mitigation
    renter = data.respondents.filter(pl.col("tenure") == "rent")["id"][0]
    extra = (
        m.filter(pl.col("id") == renter)
        .head(1)
        .with_columns(pl.lit("ds_full").alias("action"), pl.lit(99, dtype=pl.Int64).alias("year"))
    )
    errs = _broken(data, "mitigation_actions", pl.concat([m, extra]))
    assert any("cannot 'ds_full'" in e for e in errs)


def test_validator_rejects_unknown_id(data: SurveyData) -> None:
    v = data.vignettes
    extra = v.head(1).with_columns(pl.lit(10**6, dtype=pl.Int64).alias("id"))
    errs = _broken(data, "vignettes", pl.concat([v, extra]))
    assert any("not in respondents" in e for e in errs)


def test_validator_rejects_duplicate_key(data: SurveyData) -> None:
    v = data.vignettes
    errs = _broken(data, "vignettes", pl.concat([v, v.head(1)]))
    assert any("share a key" in e for e in errs)


def test_validator_rejects_unknown_column_and_bad_value(data: SurveyData) -> None:
    v = data.vignettes
    assert _broken(data, "vignettes", v.with_columns(pl.lit(1).alias("mystery")))
    assert _broken(data, "vignettes", v.with_columns(pl.lit(-5.0).alias("stated_delay_min")))
    r = data.respondents
    assert _broken(data, "respondents", r.with_columns(pl.lit("lodger").alias("tenure")))


def test_validator_reports_missing_table(data: SurveyData) -> None:
    tables = {k: v for k, v in data.tables.items() if k != "vignettes"}
    assert validate_tables(tables).errors == ["missing table vignettes"]


# ------------------------------------------------------------------ facts


def test_suite_passes_every_fact_on_truth(cfg: Config, data: SurveyData) -> None:
    res = run_suite(data.tables, cfg)
    failing = {f: res.facts[f].checks for f in STYLIZED_FACTS if res.status(f) != "pass"}
    assert not failing, failing


def test_planted_errors_are_caught_fast() -> None:
    res = planted_error_check(truth_config(), mode="flipped", reps=30, workers=4)
    assert res["baseline_all_pass"]
    missed = [p.fact for p in res["planted"] if not p.caught]
    assert not missed, missed


@pytest.mark.slow
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("mode", ["flipped", "off"])
def test_planted_errors_are_caught_full(seed: int, mode: str) -> None:
    """M4 acceptance at default N and bootstrap reps."""
    res = planted_error_check(load_config(overrides=[f"seed={seed}"]), mode=mode)
    assert res["baseline_all_pass"]
    assert res["all_caught"], [p.fact for p in res["planted"] if not p.caught]
    if mode == "flipped":
        assert all(p.reversed for p in res["planted"])
        assert not any(p.false_alarms for p in res["planted"])


# ------------------------------------------------------------------ bridge


@pytest.mark.parametrize("name", ["rules", "random"])
def test_backend_answers_validate(cfg: Config, name: str) -> None:
    design = make_design(cfg).subset(set(range(150)))
    be_cfg = load_config(overrides=[*FAST, f"backend.name={name}"])
    ans = answer_with_backend(make_backend(be_cfg), design, be_cfg)
    rep = ans.validate()
    assert rep.ok, rep.errors[:5]
    assert ans.vignettes.height == design.vignette_designs.height
    # one action at most per respondent-year
    per_year = ans.mitigation.group_by("id", "year").agg(pl.col("taken").sum())
    assert per_year["taken"].max() <= 1
    again = answer_with_backend(make_backend(be_cfg), design, be_cfg)
    assert ans.vignettes.equals(again.vignettes)


def test_random_backend_fails_the_suite(cfg: Config) -> None:
    design = make_design(cfg)
    be_cfg = load_config(overrides=[*FAST, "backend.name=random"])
    ans = answer_with_backend(make_backend(be_cfg), design, be_cfg)
    res = run_suite(ans.tables, be_cfg, reps=30)
    assert sum(res.status(f) == "pass" for f in STYLIZED_FACTS) <= 1
