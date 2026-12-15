"""Experiment grids: policy x backend x template x weather x variant x seed.

    gye-grid configs/grids/main.yaml                  # run what is missing, then collect
    gye-grid configs/grids/main.yaml --count          # number of cells
    gye-grid configs/grids/main.yaml --shard 3/64     # one Slurm array task's share
    gye-grid configs/grids/main.yaml --collect-only

Every cell is one ordinary run (:func:`gye_abm.run.run`) with its own directory,
Parquet tables and manifest, so any cell can be rerun alone from its manifest.
A cell is skipped when its manifest is there and its spec has not changed: the
config files, overrides and trained-model files it names. A code change does *not*
invalidate cells (the manifest records the commit); use ``--force``.

Cells are ordered by seed first, so a grid stopped early is still balanced.

``--collect`` stacks every cell's ``outcomes`` (and ``regret``) into one table per
grid, ``{out}/{name}/outcomes.parquet``. Analysis reads only those.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.stats import qmc

from gye_abm.config import TemplateName, WeatherName, load_config
from gye_abm.manifest import git_commit
from gye_abm.parallel import (
    available_cpus,
    configure_worker_threads,
    detect_rank_shard,
    process_pool,
)

log = logging.getLogger("gye_abm.grid")

ROOT = Path(__file__).resolve().parents[2]
KEYS = ("variant", "template", "weather", "policy", "backend", "seed")
# Workers are replaced after about this many cells, so memory cannot creep up.
CELLS_PER_WORKER = 250


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SeedRange(_Strict):
    start: int = Field(ge=0)
    n: int = Field(ge=1)


class LHSParam(_Strict):
    """One swept parameter. ``set`` lists overrides with ``{v}`` for the drawn value;
    ``scale`` lists config paths whose default is multiplied by it."""

    low: float
    high: float
    log: bool = False
    set: list[str] = Field(default_factory=list)
    scale: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> LHSParam:
        if not self.low < self.high:
            raise ValueError("low must be below high")
        if not (self.set or self.scale):
            raise ValueError("an LHS parameter needs `set` or `scale`")
        return self


class LHSConfig(_Strict):
    """Latin hypercube over placeholder parameters; each point is one variant."""

    n: int = Field(ge=2)
    seed: int = 0
    params: dict[str, LHSParam]


class GridBackend(_Strict):
    overrides: list[str]
    valid_templates: list[TemplateName] | None = Field(
        None, description="Where this backend was trained; other cells are flagged, not skipped."
    )
    valid_weather: list[WeatherName] | None = None
    note: str = ""


class GridConfig(_Strict):
    name: str = Field(pattern=r"^[a-z0-9_]+$")
    configs: list[str] = Field(default_factory=list, description="Base config files.")
    overrides: list[str] = Field(default_factory=list)
    policies: list[str] = Field(description="File stems in configs/policies.")
    templates: list[TemplateName]
    weather: list[WeatherName]
    backends: dict[str, GridBackend]
    seeds: SeedRange
    lhs: LHSConfig | None = None
    refit_behavioral: bool = Field(
        False, description="Fit a behavioral model per LHS variant, on that variant's truth."
    )
    tables: list[str] = Field(
        default_factory=lambda: ["outcomes"], description="Tables each run writes."
    )
    plan: str | None = Field(
        "analysis/plan.md", description="Analysis plan whose hash goes into every manifest."
    )

    @model_validator(mode="after")
    def _check(self) -> GridConfig:
        if "outcomes" not in self.tables:
            raise ValueError("tables must include outcomes")
        if self.refit_behavioral and self.lhs is None:
            raise ValueError("refit_behavioral needs an lhs section")
        return self


def load_grid(path: str | Path, overrides: Sequence[str] = ()) -> GridConfig:
    data = yaml.safe_load(Path(path).read_text())
    for o in overrides:
        key, raw = o.split("=", 1)
        node = data
        *parents, leaf = key.split(".")
        for k in parents:
            node = node.setdefault(k, {})
        node[leaf] = yaml.safe_load(raw)
    return GridConfig.model_validate(data)


# ------------------------------------------------------------------- variants


def lhs_values(lhs: LHSConfig) -> list[dict[str, float]]:
    u = qmc.LatinHypercube(d=len(lhs.params), rng=np.random.default_rng(lhs.seed)).random(lhs.n)
    out = []
    for row in u:
        point = {}
        for x, (name, p) in zip(row, lhs.params.items(), strict=True):
            if p.log:
                v = float(np.exp(np.log(p.low) + x * (np.log(p.high) - np.log(p.low))))
            else:
                v = float(p.low + x * (p.high - p.low))
            point[name] = float(f"{v:.6g}")
        out.append(point)
    return out


def _default_at(base: dict[str, Any], path: str) -> float:
    node: Any = base
    for k in path.split("."):
        node = node[k]
    return float(node)


def variants(g: GridConfig) -> dict[str, list[str]]:
    """Variant name -> overrides. Without an ``lhs`` section there is one, ``default``."""
    if g.lhs is None:
        return {"default": []}
    base = load_config([ROOT / c for c in g.configs], g.overrides).model_dump(mode="json")
    out = {}
    for i, point in enumerate(lhs_values(g.lhs)):
        ov = []
        for name, v in point.items():
            p = g.lhs.params[name]
            ov += [s.replace("{v}", repr(v)) for s in p.set]
            ov += [f"{path}={_default_at(base, path) * v!r}" for path in p.scale]
        out[f"v{i:03d}"] = ov
    return out


def behavioral_dir(g: GridConfig, variant: str, out: Path) -> Path:
    return out / g.name / "models" / variant


# ---------------------------------------------------------------------- cells


def _file_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def _inputs(files: Sequence[str], overrides: Sequence[str]) -> dict[str, str]:
    """Hashes of every file a cell depends on besides the code."""
    out = {f: _file_hash(ROOT / f) for f in files}
    for o in overrides:
        m = re.fullmatch(r"backend\.\w+\.(?:model|anchor)_dir=(.+)", o)
        if m:
            man = Path(m.group(1))
            man = (man if man.is_absolute() else ROOT / man) / "manifest.json"
            if man.exists():
                out[str(man.parent.name)] = _file_hash(man)
    return out


def plan_cells(g: GridConfig, out: Path) -> list[dict[str, Any]]:
    """Every cell as a plain dict. Order: seed, then the other factors."""
    var = variants(g)
    cells = []
    hashes: dict[tuple[str, ...], dict[str, str]] = {}
    for seed in range(g.seeds.start, g.seeds.start + g.seeds.n):
        for v, v_ov in var.items():
            for t in g.templates:
                for w in g.weather:
                    for pol in g.policies:
                        files = [*g.configs, f"configs/policies/{pol}.yaml"]
                        for b, spec in g.backends.items():
                            ov = [
                                *g.overrides,
                                f"landscape.template={t}",
                                f"weather={w}",
                                *v_ov,
                                *spec.overrides,
                            ]
                            if g.refit_behavioral and "backend.name=behavioral" in ov:
                                d = behavioral_dir(g, v, out)
                                ov.append(f"backend.behavioral.model_dir={d}")
                            key = (v, pol, b)
                            if key not in hashes:
                                hashes[key] = _inputs(files, ov)
                            cell = {
                                "variant": v,
                                "template": t,
                                "weather": w,
                                "policy": pol,
                                "backend": b,
                                "seed": seed,
                                "in_domain": (
                                    spec.valid_templates is None or t in spec.valid_templates
                                )
                                and (spec.valid_weather is None or w in spec.valid_weather),
                                "files": files,
                                "overrides": [*ov, f"seed={seed}"],
                                "inputs": hashes[key],
                                "tables": list(g.tables),
                            }
                            blob = json.dumps(cell, sort_keys=True).encode()
                            cell["spec_hash"] = hashlib.sha256(blob).hexdigest()[:16]
                            cell["id"] = f"{v}/{t}__{w}/{pol}__{b}/s{seed}"
                            cells.append(cell)
    return cells


def cell_dir(g: GridConfig, out: Path, cell: dict[str, Any]) -> Path:
    return out / g.name / "cells" / str(cell["id"])


def cell_done(d: Path, spec_hash: str) -> bool:
    """The manifest is written last, so a cell that has one finished."""
    f = d / "spec_hash"
    return f.exists() and (d / "manifest.json").exists() and f.read_text() == spec_hash


_GIT: dict[str, Any] | None = None


def run_cell(
    job: tuple[dict[str, Any], str, str, dict[str, Any], list[str]],
) -> tuple[str, float]:
    from gye_abm.run import run

    global _GIT
    cell, root, grid_name, extra, runtime = job
    if _GIT is None:
        _GIT = git_commit(ROOT)
    t0 = time.perf_counter()
    cfg = load_config([ROOT / f for f in cell["files"]], [*cell["overrides"], *runtime])
    d = Path(root) / grid_name / "cells"
    (d / cell["id"] / "spec_hash").unlink(missing_ok=True)
    run(
        cfg,
        d,
        run_id=cell["id"],
        tables=cell["tables"],
        git=_GIT,
        extra={"grid": grid_name, "cell": {k: cell[k] for k in (*KEYS, "in_domain")}, **extra},
    )
    (d / cell["id"] / "spec_hash").write_text(cell["spec_hash"])
    return cell["id"], time.perf_counter() - t0


def _fit_variant(job: tuple[str, list[str], list[str]]) -> str:
    from gye_abm.backends.fit_truth import fit_on_truth

    d, files, overrides = job
    out = Path(d)
    tag = hashlib.sha256(json.dumps([files, overrides]).encode()).hexdigest()[:16]
    mark = out / "fit_hash"
    if not (mark.exists() and mark.read_text() == tag):
        fit_on_truth(load_config([ROOT / f for f in files], overrides), gbt=False, out=out)
        mark.write_text(tag)
    return d


def prepare(g: GridConfig, out: Path, jobs: int | None) -> None:
    """Fit the per-variant behavioral models a sensitivity grid needs (truth seed 0)."""
    if not g.refit_behavioral:
        return
    todo = [
        (str(behavioral_dir(g, v, out)), list(g.configs), [*g.overrides, *ov, "seed=0"])
        for v, ov in variants(g).items()
    ]
    log.info("fitting %d behavioral models", len(todo))
    with process_pool(jobs) as ex:
        list(ex.map(_fit_variant, todo))


def plan_hash(g: GridConfig) -> str | None:
    if g.plan is None:
        return None
    p = ROOT / g.plan
    if not p.exists():
        raise FileNotFoundError(f"{g.plan}: write the analysis plan before running this grid")
    return _file_hash(p)


def _filter_done(
    g: GridConfig, out: Path, cells: list[dict[str, Any]], *, want_done: bool
) -> list[dict[str, Any]]:
    def _is_done(c: dict[str, Any]) -> bool:
        return cell_done(cell_dir(g, out, c), c["spec_hash"])

    if len(cells) > 256:
        with ThreadPoolExecutor(max_workers=min(16, available_cpus())) as io_pool:
            flags = list(io_pool.map(_is_done, cells))
        return [c for c, ok in zip(cells, flags, strict=True) if ok is want_done]
    return [c for c in cells if _is_done(c) is want_done]


def run_grid(
    g: GridConfig,
    out: Path,
    *,
    shard: tuple[int, int] = (0, 1),
    jobs: int | None = None,
    force: bool = False,
    runtime: Sequence[str] = (),
) -> int:
    """Run missing cells of one shard; returns how many ran.

    ``runtime`` overrides say *where* to run, not *what* (a server address, a cache
    path): they are in the manifest's config but not in the cell's spec."""
    extra = {"analysis_plan": {"path": g.plan, "sha256": plan_hash(g)}}
    prepare(g, out, jobs)
    cells = plan_cells(g, out)[shard[0] :: shard[1]]
    todo = cells if force else _filter_done(g, out, cells, want_done=False)
    log.info("%s: %d of %d cells to run", g.name, len(todo), len(cells))
    if not todo:
        return 0
    (out / g.name).mkdir(parents=True, exist_ok=True)
    work = [(c, str(out), g.name, extra, list(runtime)) for c in todo]
    t0 = time.perf_counter()
    logging.getLogger("gye_abm").setLevel(logging.WARNING)  # not one line per run
    # A fresh pool per batch, not max_tasks_per_child: in Python 3.12 that option can
    # deadlock once every worker has retired (it did, at 14 workers x 500 cells).
    batch = (jobs or available_cpus()) * CELLS_PER_WORKER
    i = 0
    for start in range(0, len(work), batch):
        with process_pool(jobs) as ex:
            futs = [ex.submit(run_cell, w) for w in work[start : start + batch]]
            for f in as_completed(futs):
                f.result()
                i += 1
                if i % max(len(todo) // 20, 1) == 0 or i == len(todo):
                    el = time.perf_counter() - t0
                    log.warning(
                        "%s: %d/%d cells, %.0fs elapsed, ~%.0fs left",
                        g.name,
                        i,
                        len(todo),
                        el,
                        el / i * (len(todo) - i),
                    )
    logging.getLogger("gye_abm").setLevel(logging.INFO)
    return len(todo)


# -------------------------------------------------------------------- collect


def collect(g: GridConfig, out: Path) -> dict[str, Path]:
    """Stack finished cells into one Parquet file per table, with the cell's factors.

    Cells whose spec no longer matches the grid are left out and counted."""
    cells = plan_cells(g, out)
    ok = _filter_done(g, out, cells, want_done=True)
    log.info("%s: collecting %d of %d cells", g.name, len(ok), len(cells))
    if not ok:
        raise RuntimeError(f"grid {g.name} has no finished cells under {out}")
    # "backend" in the raw table is the engine's name; the grid's label replaces it
    drop = {"seed", "backend", "policy", "template", "weather"}
    paths = {}
    io_workers = min(16, available_cpus()) if len(ok) > 32 else 1

    def _read_table_cell(args: tuple[str, dict[str, Any]]) -> pl.DataFrame | None:
        table_name, c = args
        p = cell_dir(g, out, c) / f"{table_name}.parquet"
        if not p.exists():
            return None  # e.g. no regret rows in a run without fires
        df = pl.read_parquet(p)
        tags = [pl.lit(c[k]).alias(k) for k in (*KEYS, "in_domain")]
        return df.drop([x for x in drop if x in df.columns]).select(*tags, pl.all())

    def _read_manifest_cell(c: dict[str, Any]) -> dict[str, Any]:
        return json.loads((cell_dir(g, out, c) / "manifest.json").read_text()) | {"_c": c}

    if io_workers > 1:
        with ThreadPoolExecutor(max_workers=io_workers) as io_pool:
            for table in [t for t in g.tables if t != "decisions"]:
                raw_frames = list(io_pool.map(_read_table_cell, [(table, c) for c in ok]))
                frames = [f for f in raw_frames if f is not None]
                if not frames:
                    continue
                paths[table] = out / g.name / f"{table}.parquet"
                pl.concat(frames, how="diagonal_relaxed").write_parquet(paths[table])
            runs = list(io_pool.map(_read_manifest_cell, ok))
    else:
        for table in [t for t in g.tables if t != "decisions"]:
            frames = [f for c in ok if (f := _read_table_cell((table, c))) is not None]
            if not frames:
                continue
            paths[table] = out / g.name / f"{table}.parquet"
            pl.concat(frames, how="diagonal_relaxed").write_parquet(paths[table])
        runs = [_read_manifest_cell(c) for c in ok]
    cost = pl.DataFrame(
        [
            {
                **{k: r["_c"][k] for k in KEYS},
                "wall_seconds": r["wall_seconds"],
                "decisions": r["decisions"],
                "decide_seconds": r["decide_seconds"],
                "hostname": r["hostname"],
                "git_sha": r["git"]["sha"],
                "git_dirty": r["git"]["dirty"],
                "plan_sha256": r["analysis_plan"]["sha256"],
            }
            for r in runs
        ]
    )
    paths["runs"] = out / g.name / "runs.parquet"
    cost.write_parquet(paths["runs"])
    if g.lhs is not None:
        pts = lhs_values(g.lhs)
        paths["variants"] = out / g.name / "variants.parquet"
        pl.DataFrame([{"variant": f"v{i:03d}", **p} for i, p in enumerate(pts)]).write_parquet(
            paths["variants"]
        )
    (out / g.name / "grid.json").write_text(
        json.dumps(
            {
                "grid": g.model_dump(mode="json"),
                "cells_planned": len(cells),
                "cells_finished": len(ok),
                "plans_used": sorted({str(x) for x in cost["plan_sha256"].unique()}),
                "commits": sorted({str(x) for x in cost["git_sha"].unique()}),
            },
            indent=2,
        )
        + "\n"
    )
    return paths


def _shard(text: str) -> tuple[int, int]:
    if text == "auto":
        return detect_rank_shard()
    i, n = (int(x) for x in text.split("/"))
    if not 0 <= i < n:
        raise argparse.ArgumentTypeError("shard must be i/n with 0 <= i < n, or 'auto'")
    return i, n


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("-o", "--set", action="append", default=[], dest="overrides")
    ap.add_argument(
        "--runtime",
        action="append",
        default=[],
        help="Machine-specific override (server URL, cache path); not part of a cell's identity.",
    )
    ap.add_argument("--out", type=Path, default=Path("runs/grids"))
    ap.add_argument("--jobs", type=int, default=available_cpus())
    ap.add_argument("--shard", type=_shard, default=(0, 1), metavar="i/n|auto")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--count", action="store_true", help="Print the number of cells and exit.")
    ap.add_argument("--prepare-only", action="store_true", help="Only fit per-variant models.")
    ap.add_argument("--collect-only", action="store_true")
    ap.add_argument("--no-collect", action="store_true", help="For Slurm array tasks.")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    configure_worker_threads()
    g = load_grid(args.config, args.overrides)
    out = args.out.resolve()
    if args.count:
        print(len(plan_cells(g, out)))
        return
    if args.prepare_only:
        prepare(g, out, args.jobs)
        return
    if not args.collect_only:
        run_grid(g, out, shard=args.shard, jobs=args.jobs, force=args.force, runtime=args.runtime)
    if not args.no_collect:
        for t, p in collect(g, out).items():
            log.info("%s -> %s", t, p)


if __name__ == "__main__":
    main()
