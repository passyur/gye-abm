"""Experiment grid: planning, sharding, resume, plan hash, LHS (M8)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from pydantic import ValidationError

from gye_abm.grid import (
    GridConfig,
    _shard,
    cell_dir,
    collect,
    lhs_values,
    load_grid,
    plan_cells,
    run_grid,
    variants,
)

from .conftest import CONFIGS

GRIDS = CONFIGS / "grids"


def _grid(**extra: object) -> GridConfig:
    return GridConfig.model_validate(
        {
            "name": "t",
            "configs": ["configs/experiments/rl_small.yaml"],
            "overrides": ["output.decision_log=none", "output.agent_snapshots=false",
                          "time.years=2"],
            "policies": ["baseline", "subsidy"],
            "templates": ["valley_town"],
            "weather": ["dry"],
            "seeds": {"start": 1, "n": 2},
            "backends": {
                "rules": {"overrides": ["backend.name=rules"]},
                "random": {"overrides": ["backend.name=random"], "valid_weather": ["normal"]},
            },
            "plan": None,
            **extra,
        }
    )  # fmt: skip


@pytest.mark.parametrize(
    ("name", "n"),
    [
        ("pilot", 4320),
        ("main", 17280),
        ("quality", 1080),
        ("sensitivity", 12288),
        ("llm", 320),
        ("main2", 51840),
        ("sensitivity2", 24576),
        ("rl_seeds", 5760),
    ],
)
def test_committed_grids_load_and_have_the_planned_size(name: str, n: int) -> None:
    g = load_grid(GRIDS / f"{name}.yaml")
    assert g.name == name
    v = 1 if g.lhs is None else g.lhs.n
    assert (
        v * len(g.policies) * len(g.templates) * len(g.weather) * len(g.backends) * g.seeds.n == n
    )


def test_grids_do_not_reuse_pilot_seeds() -> None:
    def seeds(name: str) -> set[int]:
        s = load_grid(GRIDS / f"{name}.yaml").seeds
        return set(range(s.start, s.start + s.n))

    for g in ("main", "quality", "sensitivity"):
        assert not seeds("pilot") & seeds(g)
        assert load_grid(GRIDS / f"{g}.yaml").plan == "analysis/plan.md"


def test_the_rerun_uses_new_seeds_settings_and_the_premium_survey() -> None:
    """analysis/plan2.md: nothing from the first round is reused."""

    def seeds(name: str) -> set[int]:
        s = load_grid(GRIDS / f"{name}.yaml").seeds
        return set(range(s.start, s.start + s.n))

    first = set().union(*(seeds(g) for g in ("pilot", "main", "quality", "sensitivity")))
    rerun = [seeds(g) for g in ("main2", "sensitivity2", "rl_seeds")]
    assert not first & set().union(*rerun)
    assert sum(map(len, rerun)) == len(set().union(*rerun))
    for g in ("main2", "sensitivity2", "rl_seeds"):
        assert load_grid(GRIDS / f"{g}.yaml").plan == "analysis/plan2.md"
    old, new = (load_grid(GRIDS / f"{g}.yaml") for g in ("sensitivity", "sensitivity2"))
    assert old.lhs is not None and new.lhs is not None and old.lhs.seed != new.lhs.seed
    assert "truth.premium_question=true" in new.overrides
    main = load_grid(GRIDS / "main2.yaml")
    for b in ("behavioral_mnl", "behavioral_gbt"):
        o = main.backends[b].overrides
        assert "backend.behavioral.model_dir=models/behavioral/premium_s0" in o


def test_cells_are_unique_and_flag_out_of_domain(tmp_path: Path) -> None:
    cells = plan_cells(_grid(), tmp_path)
    assert len(cells) == 8 == len({c["id"] for c in cells}) == len({c["spec_hash"] for c in cells})
    assert all(c["in_domain"] == (c["backend"] == "rules") for c in cells)


def test_shards_run_everything_once_then_resume_skips_it(tmp_path: Path) -> None:
    g = _grid()
    with pytest.raises(RuntimeError, match="no finished cells"):
        collect(g, tmp_path)
    ran = [run_grid(g, tmp_path, shard=(i, 3), jobs=1) for i in range(3)]
    assert sum(ran) == 8 and max(ran) - min(ran) <= 1
    assert run_grid(g, tmp_path, jobs=1) == 0  # all done
    d = pl.read_parquet(collect(g, tmp_path)["outcomes"])
    assert d.height == 8 and set(d["backend"]) == {"rules", "random"}

    # a half-written cell runs again
    c = plan_cells(g, tmp_path)[0]
    (cell_dir(g, tmp_path, c) / "spec_hash").unlink()
    assert run_grid(g, tmp_path, jobs=1) == 1
    # a changed factor changes the cell, so stale results are not collected
    g2 = _grid(overrides=[*g.overrides, "reward.harm_per_person=5"])
    with pytest.raises(RuntimeError, match="no finished cells"):
        collect(g2, tmp_path)


def test_a_grid_finishes_when_workers_are_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: the main grid hung once every worker had reached its cell limit."""
    monkeypatch.setattr("gye_abm.grid.CELLS_PER_WORKER", 1)
    g = _grid()
    assert run_grid(g, tmp_path, jobs=2) == 8  # four pools of two
    assert run_grid(g, tmp_path, jobs=2) == 0


def test_runtime_settings_are_not_part_of_a_cell(tmp_path: Path) -> None:
    g = _grid(policies=["baseline"], seeds={"start": 1, "n": 1})
    run_grid(g, tmp_path, jobs=1, runtime=["backend.llm.base_url=http://node7:8000/v1"])
    assert run_grid(g, tmp_path, jobs=1) == 0
    m = next(tmp_path.rglob("manifest.json")).read_text()
    assert "http://node7:8000/v1" in m  # but the run's record says where it ran


def test_plan_must_exist_and_its_hash_is_recorded(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="write the analysis plan"):
        run_grid(_grid(plan="analysis/no_such_plan.md"), tmp_path, jobs=1)
    g = _grid(plan="analysis/plan.md", policies=["baseline"], seeds={"start": 1, "n": 1})
    run_grid(g, tmp_path, jobs=1)
    m = json.loads(next(tmp_path.rglob("manifest.json")).read_text())
    full = hashlib.sha256((CONFIGS.parent / "analysis/plan.md").read_bytes()).hexdigest()
    assert len(m["analysis_plan"]["sha256"]) == 16  # a prefix is enough to spot an edit
    assert full.startswith(m["analysis_plan"]["sha256"])


def test_lhs_covers_each_range_evenly() -> None:
    g = load_grid(GRIDS / "sensitivity.yaml")
    assert g.lhs is not None
    pts = lhs_values(g.lhs)
    assert pts == lhs_values(g.lhs)  # fixed by the seed
    for k, p in g.lhs.params.items():
        x = np.array([q[k] for q in pts])
        u = (
            (np.log(x) - np.log(p.low)) / (np.log(p.high) - np.log(p.low))
            if p.log
            else (x - p.low) / (p.high - p.low)
        )
        assert sorted((u * g.lhs.n).astype(int)) == list(range(g.lhs.n))  # one per stratum
    assert len({tuple(v) for v in variants(g).values()}) == g.lhs.n


def test_bad_grids_are_rejected() -> None:
    with pytest.raises(ValidationError, match="outcomes"):
        _grid(tables=["regret"])
    with pytest.raises(ValidationError, match="lhs"):
        _grid(refit_behavioral=True)


def test_auto_shard_uses_rank_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "SLURM_ARRAY_TASK_ID",
        "SLURM_ARRAY_TASK_COUNT",
        "OMPI_COMM_WORLD_RANK",
        "OMPI_COMM_WORLD_SIZE",
        "PMI_RANK",
        "PMI_SIZE",
        "PMIX_RANK",
        "MPICH_WORLD_SIZE",
        "SLURM_PROCID",
        "SLURM_NTASKS",
    ):
        monkeypatch.delenv(var, raising=False)
    assert _shard("auto") == (0, 1)
    assert _shard("2/5") == (2, 5)
    monkeypatch.setenv("OMPI_COMM_WORLD_RANK", "1")
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "4")
    assert _shard("auto") == (1, 4)
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "3")
    monkeypatch.setenv("SLURM_ARRAY_TASK_COUNT", "8")
    assert _shard("auto") == (3, 8)
