# %% [markdown]
# # How common must runs be before policies pay?
#
# Plan: `analysis/plan_run_sweep.md`. The Jackson comparison with placeholder run events at four
# run probabilities (0 is `jackson_cal2`), against the current fire (`jackson`).
#
#     make run-sweep
#
# **SYNTHETIC GROUND TRUTH.** How people decide is synthetic; ordinary spread is fitted to real
# fires; run size and frequency are placeholders.

# %%
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analysis.jackson as J
from analysis._style import GRAY, INK, MUTED, clean, finish, name, setup
from gye_abm.metrics.ranking import ci, cube, tau

PAIR = J.PAIR
Q = {
    "jackson_cal2": 0.0,
    "jackson_runs_q10": 0.1,
    "jackson_runs_q30": 0.3,
    "jackson_runs_q100": 1.0,
}
CURRENT = "jackson"
SETUPS = {CURRENT: "current fire"} | {k: f"runs, q = {q:g}" for k, q in Q.items()}
BOOT = 2000
# the reference palette's categorical order (references/palette.md), one hue per policy
HUES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def analyse(outcomes: dict[str, pl.DataFrame]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(effects per setup, backend and policy; answers)."""
    ks = list(SETUPS)
    cubes = {k: cube(outcomes[k], backends=PAIR) for k in ks}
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
            for j, p in enumerate(pol):
                lo, hi = ci(B[:, i, b, j])
                rows.append((SETUPS[k], Q.get(k), be, p, float(E[i, b, j]), lo, hi))
    per = pl.DataFrame(
        rows,
        schema=["setup", "q", "backend", "policy", "effect_pct", "ci_lo", "ci_hi"],
        orient="row",
    )
    out: list[tuple[str, str, str, str, float, float | None, float | None]] = []
    qs = list(Q)
    for b, be in enumerate(PAIR):
        for p in pol:
            t = per.filter(
                (pl.col("backend") == be) & (pl.col("policy") == p) & pl.col("q").is_not_null()
            )
            pays = t.filter(pl.col("ci_hi") < 0).sort("q")
            first = float(pays["q"][0]) if pays.height else float("nan")
            out.append(
                (
                    "pays from q",
                    be,
                    p,
                    "smallest swept q (nan: not within sweep)",
                    first,
                    None,
                    None,
                )
            )
        for k in qs:
            i, c = ks.index(k), ks.index(CURRENT)
            lo, hi = ci(np.array([tau(x[c, b], x[i, b]) for x in B]))
            out.append(
                ("order", be, SETUPS[k], "tau against current fire", tau(E[c, b], E[i, b]), lo, hi)
            )
        for a, z in itertools.pairwise(qs):
            i, n = ks.index(a), ks.index(z)
            lo, hi = ci(np.array([tau(x[i, b], x[n, b]) for x in B]))
            what = f"tau, {SETUPS[a]} vs {SETUPS[z]}"
            out.append(("order", be, "consecutive q", what, tau(E[i, b], E[n, b]), lo, hi))
        for i, k in enumerate(ks):
            top = int(E[i, b].argmin())
            share = float((B[:, i, b].argmin(axis=1) == top).mean())
            out.append(("best", be, SETUPS[k], pol[top], float(E[i, b, top]), share, None))
    return per, pl.DataFrame(out, schema=J.SCHEMA, orient="row")


def runs(outcomes: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Fire size and losses under no policy per setup."""
    rows = []
    for k, label in SETUPS.items():
        o = outcomes[k].filter((pl.col("policy") == "baseline") & pl.col("backend").is_in(PAIR))
        lost = o["structures_destroyed_per_year"].to_numpy()
        rows.append(
            {
                "setup": label,
                "cells_burned_per_year": float(np.mean(o["cells_burned"].to_numpy())) / 10,
                "homes_lost_per_year": float(np.mean(lost)),
                "runs_losing_a_home": int((lost > 0).sum()),
                "runs": o.height,
                "harmed_per_run": float(np.mean(o["harm_proxy"].to_numpy())),
            }
        )
    return pl.DataFrame(rows)


def figure(per: pl.DataFrame, path: Path) -> None:
    f, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=False)
    pols = [p for p in per["policy"].unique(maintain_order=True).to_list() if p != "baseline"]
    xs = {0.0: 0, 0.1: 1, 0.3: 2, 1.0: 3}
    for ax, be in zip(axes, PAIR, strict=True):
        for j, p in enumerate(pols):
            t = per.filter((pl.col("backend") == be) & (pl.col("policy") == p))
            sw = t.filter(pl.col("q").is_not_null()).sort("q")
            x = np.array([xs[float(q)] for q in sw["q"]]) + (j - len(pols) / 2) * 0.035
            ax.errorbar(
                x,
                sw["effect_pct"],
                yerr=[sw["effect_pct"] - sw["ci_lo"], sw["ci_hi"] - sw["effect_pct"]],
                color=HUES[j],
                lw=1.6,
                marker="o",
                ms=4,
                capsize=0,
                label=name(p),
            )
            cur = t.filter(pl.col("q").is_null())
            ax.scatter(
                [4.2 + (j - len(pols) / 2) * 0.035],
                cur["effect_pct"],
                color=HUES[j],
                s=18,
                marker="D",
            )
        ax.axhline(0, color=INK, lw=0.8)
        ax.axvline(3.6, color=GRAY, lw=0.8, ls=":")
        ax.set_xticks([0, 1, 2, 3, 4.2], ["0", "0.1", "0.3", "1\n(every fire)", "current\nfire"])
        ax.set_xlabel("Chance that a fire event is a run", color=MUTED)
        ax.set_title(name(be), loc="left", color=INK)
        clean(ax, "y")
    axes[0].set_ylabel("Change in social cost against no policy, %")
    axes[1].legend(frameon=False, fontsize=7, loc="upper right")
    finish(
        f,
        path,
        "Policy effects as runs become more common, Jackson",
        "Teton County's people on Jackson's land, 1,200 homes, ten years, one fire a season, "
        "dry and extreme weather, 32 seeds, 95% intervals.\nOrdinary spread from the second "
        "calibration; run size is a placeholder fitted to one day of the Roosevelt Fire; run "
        "frequency is swept, not known.\nSynthetic ground truth for how people decide "
        "(analysis/plan_run_sweep.md).",
        head=0.25,
    )


def main(src: Path, out: Path) -> None:
    setup()
    out.mkdir(parents=True, exist_ok=True)
    outcomes = {k: pl.read_parquet(src / k / "outcomes.parquet") for k in SETUPS}
    J.SETUPS = SETUPS  # reuse the no-policy summary
    base = J.baselines(outcomes)
    per, answers = analyse(outcomes)
    answers = pl.concat([base, answers])
    size = runs(outcomes)
    per.write_csv(out / "effects.csv", float_precision=4)
    answers.write_csv(out / "answers.csv", float_precision=4)
    size.write_csv(out / "fire_size.csv", float_precision=2)
    figure(per, out / "run_sweep.png")
    with pl.Config(tbl_rows=200, fmt_str_lengths=60, tbl_width_chars=170, float_precision=2):
        print(answers)
        print(size)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("runs/grids"))
    ap.add_argument("--out", type=Path, default=Path("analysis/figures/run_sweep"))
    a = ap.parse_args()
    main(a.src, a.out)
