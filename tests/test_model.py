from __future__ import annotations

import json
import time
from pathlib import Path

import polars as pl

from gye_abm.agents.actions import Action, DecisionKind
from gye_abm.backends import RandomBackend, ReplayBackend, RuleBackend
from gye_abm.config import load_config
from gye_abm.model import GYEModel
from gye_abm.run import run
from tests.conftest import small_config


def _cfg(*extra: str):  # type: ignore[no-untyped-def]
    return small_config("weather=dry", "event.ignitions_per_season=1", "time.years=3", *extra)


def _initial_population(m: GYEModel) -> list[dict]:  # type: ignore[type-arg]
    return [m.residents[s].snapshot() for s in sorted(m.residents)]


def test_backend_swap_leaves_everything_outside_decisions_identical() -> None:
    """Same seed, different backends: landscape, population, ignitions, weather,
    second-home presence and tourist draws must not move."""
    cfg_r = _cfg("backend.name=rules")
    cfg_x = _cfg("backend.name=random")
    a, b = GYEModel(cfg_r), GYEModel(cfg_x)
    assert a.land.fingerprint() == b.land.fingerprint()
    assert _initial_population(a) == _initial_population(b)
    a.run()
    b.run()
    assert a.recorder.decisions != b.recorder.decisions  # the backends really differ
    assert [(t.year, t.event, t.ignition, t.wind_dir_deg) for t in a.traces] == [
        (t.year, t.event, t.ignition, t.wind_dir_deg) for t in b.traces
    ]
    assert [t.present_slots for t in a.traces] == [t.present_slots for t in b.traces]
    ya, yb = pl.DataFrame(a.recorder.yearly), pl.DataFrame(b.recorder.yearly)
    assert ya["n_tourist_groups"].to_list() == yb["n_tourist_groups"].to_list()


def test_replaying_decisions_reproduces_the_run_exactly() -> None:
    """Strongest form of the swap guarantee: a different backend that makes the
    same decisions yields a bit-identical run."""
    cfg = _cfg("output.decision_log=all")
    a = GYEModel(cfg)
    a.run()
    table = {
        (d["slot"], d["kind"], d["year"], d["event"], d["tick"]): Action(d["action"])
        for d in a.recorder.decisions
    }
    replay = ReplayBackend(table, fallback=RandomBackend())
    b = GYEModel(cfg, backend=replay)
    b.run()
    assert replay.misses == 0
    fa, fb = a.recorder.frames(), b.recorder.frames()
    for name in ("yearly", "events", "agent_events", "agents"):
        assert fa[name].equals(fb[name]), name
    da = fa["decisions"].drop("backend")
    db = fb["decisions"].drop("backend")
    assert da.equals(db)


def test_decisions_respect_masks_in_full_runs() -> None:
    m = GYEModel(_cfg("backend.name=random"))
    m.run()  # check_decision raises on any violation
    kinds = {d["kind"] for d in m.recorder.decisions}
    assert {str(k) for k in DecisionKind} <= kinds


def test_one_year_one_fire_full_size_under_a_minute() -> None:
    cfg = load_config(overrides=["weather=dry", "event.ignitions_per_season=1", "time.years=1"])
    t0 = time.perf_counter()
    m = GYEModel(cfg)
    m.run()
    dt = time.perf_counter() - t0
    assert len(m.recorder.events) == 1
    assert dt < 60, dt


def test_run_writes_outputs_and_manifest(tmp_path: Path) -> None:
    cfg = _cfg("time.years=2")
    out = run(cfg, tmp_path, run_id="r1")
    for name in ("outcomes", "yearly", "events", "agent_events", "decisions", "agents"):
        assert (out / f"{name}.parquet").exists(), name
    o = pl.read_parquet(out / "outcomes.parquet").row(0, named=True)
    for key in (
        "structures_destroyed",
        "ds_share_final",
        "harm_proxy",
        "clearance_min_mean",
        "peak_queue_max",
        "harm_per_capita_tourists",
        "harm_per_capita_residents",
        "loss_rate_renter",
        "loss_rate_homeowner",
        "private_mitigation_spend",
        "public_program_spend",
    ):
        assert key in o, key
    man = json.loads((out / "manifest.json").read_text())
    assert man["backend"]["name"] == "rules"
    assert man["noop"] is False


def test_experience_feeds_next_years_perception() -> None:
    m = GYEModel(_cfg("time.years=1"))
    before = {s: a.attrs.risk_perception for s, a in m.residents.items()}
    m.run(1)
    near = [
        r
        for r in m.recorder.agent_events
        if r["agent_type"] != "tourist"
        and r["min_dist_cells"] is not None
        and r["min_dist_cells"] <= m.cfg.adaptation.experience_radius
    ]
    assert near, "test scenario should put fire near some homes"
    moved_on = {s for s, a in m.residents.items() if a.year_joined == 1}
    bumped = [
        r["slot"]
        for r in near
        if r["slot"] not in moved_on
        and m.residents[r["slot"]].attrs.risk_perception > before[r["slot"]]
    ]
    assert bumped


def test_rule_backend_is_deterministic_given_rng() -> None:
    a, b = GYEModel(_cfg()), GYEModel(_cfg())
    a.run()
    b.run()
    assert a.recorder.decisions == b.recorder.decisions
    assert isinstance(a.backend, RuleBackend)
