"""Cross-paradigm scorecard: planning, caching, timing wrapper, report arithmetic."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from gye_abm.backends import make_backend
from gye_abm.metrics.scorecard import (
    AXES,
    ScorecardConfig,
    TimedBackend,
    WorldAxis,
    build_report,
    cell_done,
    load_cells,
    load_scorecard_config,
    outcome_cell,
    plan_cells,
    run_cell,
    save_cell,
    survey_cell,
)
from gye_abm.model import GYEModel

from .conftest import CONFIGS, small_config

RL_WORLD = str(CONFIGS / "experiments" / "rl_small.yaml")


def _sc(**extra: object) -> ScorecardConfig:
    return ScorecardConfig.model_validate(
        {
            "survey": {"truth_seeds": [0, 1], "respondents": None},
            "world": {"configs": [RL_WORLD], "years": 3, "outcome_seeds": [101, 102]},
            "backends": {
                "rules": {"family": "rules", "overrides": ["backend.name=rules"]},
                "random": {"family": "random", "overrides": ["backend.name=random"]},
                "llm": {
                    "family": "llm",
                    "overrides": ["backend.name=llm"],
                    "budget": {
                        "axes": ["survey", "outcomes"],
                        "truth_seeds": [0],
                        "respondents": 50,
                        "outcome_seeds": [101],
                        "years": 1,
                    },
                },
            },
            **extra,
        }
    )


def test_default_config_loads() -> None:
    sc = load_scorecard_config(CONFIGS / "scorecard" / "default.yaml")
    fams = {s.family for s in sc.backends.values()}
    assert {"rules", "random", "behavioral", "rl", "llm"} <= fams
    # outcome seeds are the RL evaluation seeds, never training seeds
    from gye_abm.rl.ppo import load_ppo_config

    ppo = load_ppo_config(CONFIGS / "train" / "ppo_small.yaml")
    assert set(sc.world.outcome_seeds) <= set(ppo.eval_seeds)
    assert min(sc.world.policy_seeds) < ppo.world_seed_base


def test_plan_respects_budgets_and_adds_truth_references() -> None:
    cells = plan_cells(_sc())
    by = {(c["axis"], c["label"]) for c in cells}
    assert ("policy", "rules") in by and ("policy", "llm") not in by
    llm_out = [c for c in cells if c["label"] == "llm" and c["axis"] == "outcomes"]
    assert [(c["seed"], c["years"]) for c in llm_out] == [(101, 1)]
    truth = sorted((c["label"], c["seed"]) for c in cells if c["label"].startswith("truth"))
    # full-size references for both truth seeds, plus one at the LLM's size
    assert truth == [("truth", 0), ("truth", 1), ("truth@50", 0)]
    assert len({c["file"] for c in cells}) == len(cells)
    # restricting to one backend keeps only the truth references it needs
    only = plan_cells(_sc(), ["llm"])
    assert {c["label"] for c in only} == {"llm", "truth@50"}


def test_spec_hash_tracks_overrides() -> None:
    a = plan_cells(_sc())
    sc = _sc()
    sc.backends["rules"].overrides.append("weather=normal")
    b = plan_cells(sc)
    fa = {c["file"] for c in a if c["label"] == "rules"}
    fb = {c["file"] for c in b if c["label"] == "rules"}
    assert fa.isdisjoint(fb)
    assert {c["file"] for c in a if c["label"] == "random"} == {
        c["file"] for c in b if c["label"] == "random"
    }


def test_unknown_axis_rejected() -> None:
    sc = _sc()
    sc.backends["rules"].budget.axes = ["vibes"]
    with pytest.raises(ValueError, match="unknown axes"):
        plan_cells(sc)
    assert set(AXES) == {"survey", "outcomes", "policy"}


def test_timed_backend_is_transparent() -> None:
    cfg = small_config("time.years=1", "seed=3", "output.decision_log=none")
    plain = GYEModel(cfg)
    plain.run()
    timed_be = TimedBackend(make_backend(cfg))
    timed = GYEModel(cfg, backend=timed_be)
    timed.run()
    assert plain.recorder.summary() == timed.recorder.summary()
    assert timed_be.decisions > 0 and timed_be.seconds > 0


def test_outcome_cell_metrics() -> None:
    world = WorldAxis(configs=[RL_WORLD], years=1, outcome_seeds=[101])
    m = outcome_cell("rules", ["backend.name=rules"], world, 101, 1)
    vals = dict(zip(m["metric"], m["value"], strict=True))
    assert vals["years"] == 1
    assert vals["decisions"] > 0
    assert "reward_per_household_year" in vals and "harm_per_year" in vals
    assert set(m["axis"]) == {"outcomes"} and set(m["seed"]) == {101}


def test_survey_cell_truth_and_backend() -> None:
    t, tf = survey_cell("truth", [], 0, 80, 20)
    r, _ = survey_cell("random", ["backend.name=random"], 0, 80, 20)
    tv = dict(zip(t["metric"], t["value"], strict=True))
    rv = dict(zip(r["metric"], r["value"], strict=True))
    assert tv["respondents"] == rv["respondents"] == 80
    assert "jsd_event_choice" not in tv and "jsd_event_choice" in rv
    assert tv["signs_checked"] == rv["signs_checked"] > 0
    assert rv["signs_wrong_signif"] <= rv["signs_checked"] - rv["signs_match"]
    assert set(tf["status"]) <= {"pass", "fail", "n/a"}


def test_cell_cache_round_trip(tmp_path: Path) -> None:
    sc = _sc()
    cell = next(c for c in plan_cells(sc) if c["axis"] == "outcomes" and c["label"] == "llm")
    cell = {**cell, "overrides": ["backend.name=rules"]}  # no model server in tests
    assert not cell_done(tmp_path, cell)
    save_cell(tmp_path, cell, run_cell(cell))
    assert cell_done(tmp_path, cell)
    got = load_cells(tmp_path, [cell], "metrics")
    assert got is not None and set(got["family"]) == {"llm"}


def _metrics(rows: list[tuple[str, str, str, int, str, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows, schema=["backend", "family", "axis", "seed", "metric", "value"], orient="row"
    )


def test_report_gap_and_budget_marks() -> None:
    sc = ScorecardConfig.model_validate(
        {
            "world": {"years": 10, "outcome_seeds": [101, 102]},
            "backends": {
                "random": {"family": "random", "overrides": ["backend.name=random"]},
                "rules": {"family": "rules", "overrides": ["backend.name=rules"]},
                "rl_a": {"family": "rl", "overrides": ["backend.name=rl"]},
                "rl_b": {"family": "rl", "overrides": ["backend.name=rl"]},
                "llm": {"family": "llm", "overrides": ["backend.name=llm"]},
            },
        }
    )
    R = "reward_per_household_year"
    rows = []
    for s in (101, 102):
        rows += [
            ("random", "random", "outcomes", s, R, -10.0),
            ("rules", "rules", "outcomes", s, R, -30.0),
            ("rl_a", "rl", "outcomes", s, R, -1.0),
            ("rl_b", "rl", "outcomes", s, R, -3.0),
        ]
        rows += [
            (b, f, "outcomes", s, "years", 10.0)
            for b, f in [("random", "random"), ("rules", "rules"), ("rl_a", "rl"), ("rl_b", "rl")]
        ]
    rows += [
        ("llm", "llm", "outcomes", 101, R, -6.0),
        ("llm", "llm", "outcomes", 101, "years", 2.0),
    ]
    wide, md = build_report(sc, _metrics(rows))
    gap = dict(zip(wide["backend"], wide["normative_gap_closed"], strict=True))
    assert gap["random"] == 0.0
    assert gap["llm"] == pytest.approx(0.5)  # ceiling = mean(rl) = -2
    assert gap["rules"] == pytest.approx(-2.5)  # worse than random
    text = "\n".join(md)
    assert "**1 world seed(s) × 2 yr**" in text  # llm: reduced budget
    assert "| rl | 2 |" in text  # spread across RL members
    assert "not evidence that any backend is realistic" in text
