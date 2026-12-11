# %% [markdown]
# # The Jackson comparison again, with calibrated fire spread
#
# Plan: the last step of `analysis/plan_fire_calibration.md` (and, with `--second`, of
# `plan_fire_calibration2.md`). Same seeds, policies and backends as `analysis/jackson.py`; only the
# fire settings differ (`configs/fire/calibrated.yaml`, `calibrated2.yaml`).
#
#     make jackson-cal        # current against the first calibration
#     make jackson-cal2       # current, first and second calibration
#
# **SYNTHETIC GROUND TRUTH.** How people decide is synthetic; fire spread is fitted to real fires.

# %%
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analysis.jackson as J
from analysis._style import AQUA, BLUE, GRAY, INK, clean, finish, name, setup
from gye_abm.metrics.ranking import ci, cube, tau

PAIR = J.PAIR
LAND_KEYS = {"made-up land": "jackson_madeup", "Jackson": "jackson"}
# grid-name suffix -> name of the fire settings
FIRST_RUN = {"": "current", "_cal": "calibrated fire"}
SECOND_RUN = {"": "current", "_cal": "first calibration", "_cal2": "second calibration"}
FIRES: dict[str, str] = {}
SETUPS: dict[str, str] = {}  # grid name -> label
BOOT = 2000


def configure(second: bool) -> None:
    """Which fire settings to compare: current and the first calibration, or all three."""
    FIRES.clear()
    FIRES.update(SECOND_RUN if second else FIRST_RUN)
    SETUPS.clear()
    for v, fire in FIRES.items():
        for land, k in LAND_KEYS.items():
            SETUPS[f"{k}{v}"] = land if not v else f"{land}, {fire}"


def pairs() -> list[tuple[str, str]]:
    """(earlier, later) fire settings compared."""
    vs = list(FIRES)
    return [("", v) for v in vs[1:]] + [(vs[1], v) for v in vs[2:]]


configure(False)


def analyse(outcomes: dict[str, pl.DataFrame]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(effects per setup, backend and policy; answers)."""
    cubes = {k: cube(v, backends=PAIR) for k, v in outcomes.items()}
    ks = list(SETUPS)
    pol, seeds = cubes[ks[0]].policies, cubes[ks[0]].seeds
    if any(cubes[k].policies != pol or cubes[k].seeds != seeds for k in ks):
        raise ValueError("setups differ in policies or seeds")
    g = np.random.default_rng(0)
    draws = [g.integers(0, len(seeds), len(seeds)) for _ in range(BOOT)]
    E = np.stack([cubes[k].effects() for k in ks])
    B = np.stack([np.stack([cubes[k].effects(s) for k in ks]) for s in draws])
    rows = []
    for i, k in enumerate(ks):
        for b, be in enumerate(PAIR):
            rank = np.argsort(np.argsort(E[i, b])) + 1
            for j, p in enumerate(pol):
                lo, hi = ci(B[:, i, b, j])
                rows.append((SETUPS[k], be, p, float(E[i, b, j]), lo, hi, int(rank[j])))
    per = pl.DataFrame(
        rows,
        schema=["setup", "backend", "policy", "effect_pct", "ci_lo", "ci_hi", "rank"],
        orient="row",
    )
    out: list[tuple[str, str, str, str, float, float | None, float | None]] = []
    several = len(pairs()) > 1
    for land, key in LAND_KEYS.items():
        for b, be in enumerate(PAIR):
            for va, vb in pairs():
                i, n = ks.index(key + va), ks.index(key + vb)
                lo, hi = ci(np.array([tau(x[i, b], x[n, b]) for x in B]))
                what = f"{FIRES[va]} vs {FIRES[vb]}"
                out.append(("order", be, land, f"tau, {what}", tau(E[i, b], E[n, b]), lo, hi))
                for j, p in enumerate(pol):
                    lo, hi = ci(B[:, n, b, j] - B[:, i, b, j])
                    d = float(E[n, b, j] - E[i, b, j])
                    out.append(
                        ("change, points", be, p, f"{land}: {what}" if several else land, d, lo, hi)
                    )
            for v in FIRES:
                at = ks.index(key + v)
                top = int(E[at, b].argmin())
                share = float((B[:, at, b].argmin(axis=1) == top).mean())
                row = ("best", be, SETUPS[key + v], pol[top], float(E[at, b, top]), share, None)
                out.append(row)
    disc, code = pol.index("insurance_discount"), pol.index("code")
    for i, k in enumerate(ks):
        for b, be in enumerate(PAIR):
            lo, hi = ci(B[:, i, b, disc] - B[:, i, b, code])
            out.append(
                (
                    "discount minus code",
                    be,
                    SETUPS[k],
                    "points",
                    float(E[i, b, disc] - E[i, b, code]),
                    lo,
                    hi,
                )
            )
    return per, pl.DataFrame(out, schema=J.SCHEMA, orient="row")


def fire_size(outcomes: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Cells burned per year under no policy. Added after the runs (plan: Deviations)."""
    return pl.concat(
        [
            outcomes[k]
            .filter((pl.col("policy") == "baseline") & pl.col("backend").is_in(PAIR))
            .group_by("weather")
            .agg(
                (pl.col("cells_burned").mean() / 10).alias("cells_burned_per_year"),
                pl.col("structures_destroyed_per_year").max().alias("most_homes_lost_per_year"),
            )
            .with_columns(pl.lit(label).alias("setup"))
            for k, label in SETUPS.items()
        ]
    ).select(["setup", "weather", "cells_burned_per_year", "most_homes_lost_per_year"])


def figure(per: pl.DataFrame, path: Path, plan: str) -> None:
    order = (
        per.filter((pl.col("setup") == "made-up land") & (pl.col("backend") == "rules"))
        .sort("effect_pct", descending=True)["policy"]
        .to_list()
    )
    y = np.arange(len(order))
    f, axes = plt.subplots(2, 2, figsize=(10, 7.6), sharey=True)
    colors = [GRAY, BLUE] if len(FIRES) == 2 else [GRAY, AQUA, BLUE]
    dys = np.linspace(0.15, -0.15, len(FIRES)) if len(FIRES) == 2 else (0.24, 0.0, -0.24)
    for r, (land, key) in enumerate(LAND_KEYS.items()):
        for c, be in enumerate(PAIR):
            ax = axes[r, c]
            for v, color, dy in zip(FIRES, colors, dys, strict=True):
                setup_, label = SETUPS[key + v], FIRES[v].capitalize()
                label = "Current fire" if not v else label
                t = per.filter((pl.col("setup") == setup_) & (pl.col("backend") == be))
                t = t.join(pl.DataFrame({"policy": order, "y": y}), on="policy").sort("y")
                ax.hlines(t["y"] + dy, t["ci_lo"], t["ci_hi"], color=color, lw=2)
                ax.scatter(t["effect_pct"], t["y"] + dy, color=color, s=34, zorder=3, label=label)
            ax.axvline(0, color=INK, lw=0.8)
            ax.set_title(f"{land[0].upper()}{land[1:]}: {name(be)}", loc="left", color=INK)
            ax.set_yticks(y, [name(p) for p in order])
            clean(ax, "x")
            if r == 1:
                ax.set_xlabel("Change in social cost against no policy, %")
    axes[0, 1].legend(frameon=False, loc="lower right", fontsize=8)
    finish(
        f,
        path,
        "Policy effects with the current fire spread and with spread calibrated on real fires",
        "Teton County's people, 1,200 homes, ten years, dry and extreme weather, 32 seeds, "
        "95% intervals.\nSynthetic ground truth for how people decide; fire spread fitted to "
        f"three real fires ({plan}).",
    )


def main(src: Path, out: Path, second: bool) -> None:
    configure(second)
    setup()
    out.mkdir(parents=True, exist_ok=True)
    outcomes = {k: pl.read_parquet(src / k / "outcomes.parquet") for k in SETUPS}
    J.SETUPS = SETUPS  # reuse the no-policy summary for these setups
    base = J.baselines(outcomes)
    per, answers = analyse(outcomes)
    answers = pl.concat([base, answers])
    per.write_csv(out / "effects.csv", float_precision=4)
    answers.write_csv(out / "answers.csv", float_precision=4)
    sizes = fire_size(outcomes).sort(["setup", "weather"])
    sizes.write_csv(out / "fire_size.csv", float_precision=1)
    plan = "analysis/plan_fire_calibration" + ("2.md" if second else ".md")
    figure(per, out / f"jackson_calibrated{'2' if second else ''}.png", plan)
    with pl.Config(tbl_rows=200, fmt_str_lengths=60, tbl_width_chars=170, float_precision=2):
        print(answers)
        print(per)
        print(sizes)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("runs/grids"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--second", action="store_true", help="add the second calibration")
    a = ap.parse_args()
    out = a.out or Path("analysis/figures/jackson_calibrated" + ("2" if a.second else ""))
    main(a.src, out, a.second)
