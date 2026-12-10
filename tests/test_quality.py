"""Oracle, regret, social cost, probes and policy rankings (M8)."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import pytest

from gye_abm.backends import make_backend
from gye_abm.metrics.quality import ALTERATIONS, agreement, ask, battery, flips, summarize
from gye_abm.metrics.ranking import (
    PRIMARY,
    cube,
    effect_table,
    reliability,
    reversals,
    tau,
    tau_table,
)
from gye_abm.model import GYEModel

from .conftest import small_config

HOT = ["weather=extreme", "time.years=3", "event.ignitions_per_year=1"]


def _run(*ov: str) -> GYEModel:
    m = GYEModel(small_config(*ov))
    m.run()
    return m


# ---------------------------------------------------------------- oracle and regret


@pytest.fixture(scope="module")
def regret_run() -> GYEModel:
    return _run("seed=3", "weather=extreme", "time.years=3", "output.oracle_regret=true")


def test_measuring_regret_does_not_change_the_run(regret_run: GYEModel) -> None:
    plain = _run("seed=3", "weather=extreme", "time.years=3")
    a, b = plain.recorder.frames(), regret_run.recorder.frames()
    assert set(b) - set(a) == {"regret"}
    for t in ("yearly", "events", "agent_events"):
        assert a[t].equals(b[t]), t


def test_oracle_is_never_harmed_more(regret_run: GYEModel) -> None:
    r = regret_run.recorder.frames()["regret"]
    assert r.height > 0
    assert (r["oracle_harm"] <= r["cost_harm"]).all()
    assert r["cost_harm"].sum() + r["cost_evacuation"].sum() >= (
        r["oracle_harm"].sum() + r["oracle_evacuation"].sum()
    )


def test_oracle_backend_has_no_regret_against_itself() -> None:
    m = _run(
        "seed=3", "weather=extreme", "time.years=2", "backend.name=oracle",
        "output.oracle_regret=true",
    )  # fmt: skip
    r = m.recorder.frames()["regret"]
    for k in ("harm", "evacuation", "structure"):
        assert (r[f"cost_{k}"] == r[f"oracle_{k}"]).all(), k


def test_worry_is_recorded_before_the_fire_changes_it() -> None:
    m = _run("seed=3", "weather=extreme", "time.years=1")
    ae = m.recorder.frames()["agent_events"]
    warned = ae.filter((pl.col("warning") > 0) & (pl.col("agent_type") != "tourist"))
    now = {a.slot: a.attrs.risk_perception for a in m.residents.values()}
    rise = [now[s] - w for s, w in warned.select("slot", "worry_before").iter_rows() if s in now]
    assert rise and np.mean(rise) > 0


def test_social_cost_is_the_sum_of_its_parts_and_leaves_out_transfers() -> None:
    s = _run("seed=3", "weather=extreme", "time.years=3").recorder.summary()
    parts = [s[f"social_{k}"] for k in ("structure", "harm", "mitigation", "evacuation", "move")]
    assert all(p >= 0 for p in parts)
    assert s[PRIMARY] == pytest.approx(sum(parts) / s["household_years"])


# ------------------------------------------------------------------------- probes


@pytest.fixture(scope="module")
def cases() -> list[Any]:
    return battery([small_config("time.years=2", "seed=5", "weather=dry")], per_kind=12)


def test_battery_covers_every_kind_and_is_reproducible(cases: list[Any]) -> None:
    assert len({str(o.kind) for o, _ in cases}) == 4
    assert all(len(m) > 1 for _, m in cases)  # only real choices
    again = battery([small_config("time.years=2", "seed=5", "weather=dry")], per_kind=12)
    assert [o for o, _ in again] == [o for o, _ in cases]


def test_agreement_counts_matching_pairs() -> None:
    a = np.array([["x", "x"], ["x", "y"], ["x", "x"]], dtype=object)
    assert agreement(a).tolist() == pytest.approx([1.0, 1 / 3])
    with pytest.raises(ValueError, match="two repeats"):
        agreement(a[:1])


def test_probes_see_worry_but_not_what_the_rules_ignore(cases: list[Any]) -> None:
    be = make_backend(small_config("backend.name=rules"))
    assert (ask(be, cases, 2, seed=1) == ask(be, cases, 2, seed=1)).all()
    _, lo, hi = ALTERATIONS["years_in_area"]
    assert flips(be, cases, lo, hi, 5, seed=1).sum() == 0
    _, lo, hi = ALTERATIONS["risk_perception"]
    f = flips(be, cases, lo, hi, 5, seed=1)
    assert f.mean() > 0
    t = summarize(f, cases, backend="rules")
    assert t["kind"][0] == "all" and t["n_cases"][0] == len(cases)


# ----------------------------------------------------------------------- rankings


def _fake(effects: dict[str, list[float]], noise: float, seeds: int = 30) -> pl.DataFrame:
    """Known effects (% of baseline) on paired, noisy seeds."""
    g = np.random.default_rng(0)
    rows = []
    for w in ("dry", "normal"):
        for s in range(seeds):
            level = 1000 * (1 + 0.3 * g.standard_normal())  # shared: pairing removes it
            for b, eff in effects.items():
                for p, e in zip(["baseline", "p1", "p2", "p3"], [0.0, *eff], strict=True):
                    v = level * (1 + e / 100) + noise * g.standard_normal()
                    rows.append({"backend": b, "policy": p, "template": "t", "weather": w,
                                 "seed": s, PRIMARY: v})  # fmt: skip
    return pl.DataFrame(rows)


def test_rankings_recover_known_effects_and_reversals() -> None:
    c = cube(_fake({"a": [-20, -10, 5], "b": [-10, -20, 5]}, noise=5))
    boot = c.boot(300)
    t = effect_table(c, boot)
    a = t.filter(pl.col("backend") == "a")
    assert a["effect_pct"].to_list() == pytest.approx([-20, -10, 5], abs=1)
    assert a["rank"].to_list() == [1, 2, 3]
    assert ((a["ci_lo"] < a["effect_pct"]) & (a["effect_pct"] < a["ci_hi"])).all()
    assert tau_table(c, boot)["tau"][0] == pytest.approx(1 / 3)
    assert min(reliability(c, splits=20)) > 0.95
    st = {(r["policy_1"], r["policy_2"]): r["status"] for r in reversals(c, boot).to_dicts()}
    assert st == {("p1", "p2"): "confirmed", ("p1", "p3"): "agree", ("p2", "p3"): "agree"}


def test_noise_is_reported_as_unresolved_not_as_agreement() -> None:
    c = cube(_fake({"a": [0.1, 0, 0], "b": [0, 0.1, 0]}, noise=150, seeds=10))
    assert set(reversals(c, c.boot(300))["status"]) == {"unresolved"}


def test_missing_cells_and_flat_rankings() -> None:
    df = _fake({"a": [1, 2, 3], "b": [1, 2, 3]}, noise=0)
    with pytest.raises(ValueError, match="missing cells"):
        cube(df[:-1])
    assert tau(np.zeros(3), np.arange(3)) == 0.0  # a tie everywhere says nothing
