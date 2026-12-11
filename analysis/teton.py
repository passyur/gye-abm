# %% [markdown]
# # Follow-up: do the policy results change with Teton County's people?
#
# Exploratory. The questions were written down in `analysis/plan_teton.md` before the runs.
#
#     make teton
#
# **SYNTHETIC GROUND TRUTH, and made-up land.** Says whether earlier conclusions survive a town with
# Teton County's people, not what would work in Jackson.

# %%
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis._style import BLUE, GRAY, INK, clean, finish, name, setup
from gye_abm.metrics.ranking import EffectCube, ci, cube, reliability, tau

PAIR = ["rules", "behavioral_mnl"]
SETUPS = {
    "teton_default": "default",
    "teton_default_tourists": "default, Teton's tourists",
    "teton": "Teton",
    "teton_signups": "Teton, sign-ups",
}
ALERTS = "tourist_alerts"
BOOT = 2000


def analyse(cubes: dict[str, EffectCube], n_boot: int = BOOT) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(effect of each policy per setup and backend, answers to the plan's questions)."""
    ks = list(SETUPS)
    first = cubes[ks[0]]
    pol, seeds = first.policies, first.seeds
    if any(cubes[k].policies != pol or cubes[k].seeds != seeds for k in ks):
        raise ValueError("setups differ in policies or seeds")
    g = np.random.default_rng(0)
    # one seed draw for every setup
    draws = [g.integers(0, len(seeds), len(seeds)) for _ in range(n_boot)]
    E = np.stack([cubes[k].effects() for k in ks])  # setup, backend, policy
    B = np.stack([np.stack([cubes[k].effects(s) for k in ks]) for s in draws])

    rows = []
    for i, k in enumerate(ks):
        for b, be in enumerate(PAIR):
            rank = np.argsort(np.argsort(E[i, b])) + 1
            base = float(cubes[k].cost[b, 0].mean())
            for j, p in enumerate(pol):
                lo, hi = ci(B[:, i, b, j])
                rows.append((SETUPS[k], be, p, E[i, b, j], lo, hi, int(rank[j]), base))
    cols = ["setup", "backend", "policy", "effect_pct", "ci_lo", "ci_hi", "rank", "baseline_usd"]
    per = pl.DataFrame(rows, schema=cols, orient="row")

    out: list[tuple[str, str, str, str, float, float | None, float | None]] = []
    d0, dt, te = ks.index("teton_default"), ks.index("teton_default_tourists"), ks.index("teton")
    a = pol.index(ALERTS)
    others = [j for j in range(len(pol)) if j != a]
    disc, code = pol.index("insurance_discount"), pol.index("code")
    rel = reliability(cubes["teton_default"])
    for b, be in enumerate(PAIR):
        lo, hi = ci(np.array([tau(x[d0, b], x[te, b]) for x in B]))
        est = tau(E[d0, b], E[te, b])
        out.append(("1 order", be, "default vs Teton", "Kendall's tau", est, lo, hi))
        out.append(("1 order", be, "default", "tau with itself", float(rel[b]), None, None))
    for i, k in enumerate(ks):
        for b, be in enumerate(PAIR):
            rank = int((E[i, b] < E[i, b, a]).sum()) + 1
            out.append(("2 alerts", be, SETUPS[k], "rank", rank, None, None))
            lo, hi = ci(B[:, i, b][:, others].min(axis=1) - B[:, i, b, a])
            lead = E[i, b, others].min() - E[i, b, a]
            out.append(("2 alerts", be, SETUPS[k], "lead, points", lead, lo, hi))
    for b, be in enumerate(PAIR):
        for j, p in enumerate(pol):
            for to, what in ((dt, "tourists alone"), (te, "all of Teton")):
                lo, hi = ci(B[:, to, b, j] - B[:, d0, b, j])
                est = E[to, b, j] - E[d0, b, j]
                out.append(("3 change, points", be, p, what, est, lo, hi))
    for i, k in enumerate(ks):
        for b, be in enumerate(PAIR):
            lo, hi = ci(B[:, i, b, disc] - B[:, i, b, code])
            est = E[i, b, disc] - E[i, b, code]
            out.append(("4 discount minus code", be, SETUPS[k], "points", est, lo, hi))
    schema = dict.fromkeys(["question", "backend", "item", "quantity"], pl.String) | dict.fromkeys(
        ["estimate", "lo", "hi"], pl.Float64
    )
    return per, pl.DataFrame(out, schema=schema, orient="row")


# %% Figure
def fig(per: pl.DataFrame, path: Path) -> None:
    show = {"default": GRAY, "Teton": BLUE}
    labels = {"default": "Default town", "Teton": "Teton County's people"}
    order = (
        per.filter((pl.col("setup") == "default") & (pl.col("backend") == "rules"))
        .sort("effect_pct", descending=True)["policy"]
        .to_list()
    )
    f, axes = plt.subplots(1, 2, figsize=(9.5, 4.6), sharey=True, sharex=True)
    for ax, be in zip(axes, PAIR, strict=True):
        for off, (s, color) in zip((0.15, -0.15), show.items(), strict=True):
            t = per.filter((pl.col("setup") == s) & (pl.col("backend") == be))
            t = t.sort(pl.col("policy").replace_strict({p: i for i, p in enumerate(order)}))
            y = np.arange(len(order)) + off
            ax.hlines(y, t["ci_lo"], t["ci_hi"], color=color, lw=2)
            ax.scatter(t["effect_pct"], y, s=46, color=color, zorder=3, label=labels[s])
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_yticks(range(len(order)), [name(p) for p in order])
        ax.set_title(name(be), loc="left", color=INK)
        ax.set_xlabel("Change in social cost against no policy, %")
        clean(ax)
    axes[1].legend(frameon=False, loc="lower left")
    finish(
        f,
        path,
        "Effect of each policy in the default town and with Teton County's people",
        "Dry and extreme weather, 48 seeds, 95% intervals. "
        "Synthetic ground truth; the land is made up in both.",
    )


def main(src: Path, out: Path) -> None:
    setup()
    out.mkdir(parents=True, exist_ok=True)
    cubes = {k: cube(pl.read_parquet(src / k / "outcomes.parquet"), backends=PAIR) for k in SETUPS}
    per, answers = analyse(cubes)
    per.write_csv(out / "teton_effects.csv", float_precision=4)
    answers.write_csv(out / "teton_answers.csv", float_precision=4)
    fig(per, out / "teton.png")
    with pl.Config(tbl_rows=120, fmt_str_lengths=60, tbl_width_chars=160, float_precision=2):
        print(answers)
        print(per.filter(pl.col("setup").is_in(["default", "Teton"])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("runs/grids"))
    ap.add_argument("--out", type=Path, default=Path("analysis/figures/teton"))
    a = ap.parse_args()
    main(a.src, a.out)
