# %% [markdown]
# # Follow-up: do the policy results change on Jackson's real land?
#
# Exploratory. The questions were written down in `analysis/plan_jackson.md` before the runs.
#
#     make jackson
#
# **SYNTHETIC GROUND TRUTH.** The terrain, roads and buildings are real; how people decide is not.

# %%
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis._style import BLUE, GRAY, INK, clean, finish, name, setup
from gye_abm.config import FUEL_NAMES, load_config
from gye_abm.metrics.ranking import EffectCube, ci, cube, reliability, tau
from gye_abm.world.landscape import generate_landscape

PAIR = ["rules", "behavioral_mnl"]
FIRST, LAST = "jackson_madeup", "jackson"
SETUPS = {
    FIRST: "made-up land",
    "jackson_survey": "made-up land, survey",
    "jackson_land": "real land",
    LAST: "Jackson",
}
HOMES = 1200
BASE = {
    "structures_destroyed_per_year": "homes and lodgings lost per year",
    "harm_proxy": "people harmed in ten years",
    "social_cost_per_household_year": "social cost, $ per household-year",
}
PARTS = [
    "structures_destroyed_per_year",
    "harm_proxy",
    "public_program_spend",
    "private_mitigation_spend",
    "social_cost_per_household_year",
]
BOOT = 2000
SCHEMA = dict.fromkeys(["question", "backend", "item", "quantity"], pl.String) | dict.fromkeys(
    ["estimate", "lo", "hi"], pl.Float64
)


def baselines(outcomes: dict[str, pl.DataFrame], n_boot: int = BOOT) -> pl.DataFrame:
    """Question 1: how bad fire is under no policy."""
    rows = []
    for k, label in SETUPS.items():
        for be in PAIR:
            t = outcomes[k].filter((pl.col("policy") == "baseline") & (pl.col("backend") == be))
            for col, what in BASE.items():
                x = t.group_by("seed").agg(pl.col(col).mean()).sort("seed")[col].to_numpy()
                g = np.random.default_rng(0)
                lo, hi = ci(x[g.integers(0, len(x), (n_boot, len(x)))].mean(axis=1))
                rows.append(("1 no policy", be, label, what, float(x.mean()), lo, hi))
    return pl.DataFrame(rows, schema=SCHEMA, orient="row")


def analyse(cubes: dict[str, EffectCube], n_boot: int = BOOT) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(effect of each policy per setup and backend, answers to questions 2 to 4)."""
    ks = list(SETUPS)
    first = cubes[ks[0]]
    pol, seeds = first.policies, first.seeds
    if any(cubes[k].policies != pol or cubes[k].seeds != seeds for k in ks):
        raise ValueError("setups differ in policies or seeds")
    g = np.random.default_rng(0)
    draws = [g.integers(0, len(seeds), len(seeds)) for _ in range(n_boot)]
    E = np.stack([cubes[k].effects() for k in ks])  # setup, backend, policy
    B = np.stack([np.stack([cubes[k].effects(s) for k in ks]) for s in draws])

    rows = []
    for i, k in enumerate(ks):
        for b, be in enumerate(PAIR):
            rank = np.argsort(np.argsort(E[i, b])) + 1
            for j, p in enumerate(pol):
                lo, hi = ci(B[:, i, b, j])
                rows.append((SETUPS[k], be, p, float(E[i, b, j]), lo, hi, int(rank[j])))
    cols = ["setup", "backend", "policy", "effect_pct", "ci_lo", "ci_hi", "rank"]
    per = pl.DataFrame(rows, schema=cols, orient="row")

    out: list[tuple[str, str, str, str, float, float | None, float | None]] = []
    z = ks.index(LAST)
    for k in (FIRST, LAST):
        for b, be in enumerate(PAIR):
            own = float(reliability(cubes[k])[b])
            out.append(("2 order", be, SETUPS[k], "tau with itself", own, None, None))
    for b, be in enumerate(PAIR):
        lo, hi = ci(np.array([tau(x[0, b], x[z, b]) for x in B]))
        out.append(("2 order", be, "made-up land vs Jackson", "tau", tau(E[0, b], E[z, b]), lo, hi))
    for i, k in enumerate(ks):
        for b, be in enumerate(PAIR):
            top = int(E[i, b].argmin())
            share = float((B[:, i, b].argmin(axis=1) == top).mean())
            out.append(("2 best", be, SETUPS[k], pol[top], float(E[i, b, top]), None, None))
            out.append(("2 best", be, SETUPS[k], "share of resamples", share, None, None))
    for i, k in enumerate(ks[1:], start=1):
        for b, be in enumerate(PAIR):
            for j, p in enumerate(pol):
                lo, hi = ci(B[:, i, b, j] - B[:, 0, b, j])
                est = float(E[i, b, j] - E[0, b, j])
                out.append(("3 change, points", be, p, SETUPS[k], est, lo, hi))
    disc, code, alerts = (pol.index(p) for p in ("insurance_discount", "code", "tourist_alerts"))
    for i, k in enumerate(ks):
        for b, be in enumerate(PAIR):
            lo, hi = ci(B[:, i, b, disc] - B[:, i, b, code])
            est = float(E[i, b, disc] - E[i, b, code])
            out.append(("4 discount minus code", be, SETUPS[k], "points", est, lo, hi))
            rank = int((E[i, b] < E[i, b, alerts]).sum()) + 1
            out.append(("4 alerts", be, SETUPS[k], "rank", rank, None, None))
    return per, pl.DataFrame(out, schema=SCHEMA, orient="row")


# %% Figures
def fig_effects(per: pl.DataFrame, path: Path) -> None:
    show = {"made-up land": GRAY, "Jackson": BLUE}
    order = (
        per.filter((pl.col("setup") == "made-up land") & (pl.col("backend") == "rules"))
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
            ax.scatter(t["effect_pct"], y, s=46, color=color, zorder=3, label=s.capitalize())
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_yticks(range(len(order)), [name(p) for p in order])
        ax.set_title(name(be), loc="left", color=INK)
        ax.set_xlabel("Change in social cost against no policy, %")
        clean(ax)
    axes[1].legend(frameon=False, loc="best")
    finish(
        f,
        path,
        "Effect of each policy on made-up land and on Jackson's",
        "Teton County's people in both. Dry and extreme weather, 32 seeds, 95% intervals. "
        "Synthetic ground truth.",
    )


FUEL_COLORS = {
    "nonburnable": "#c9c8c2",
    "grass": "#eadf9f",
    "sagebrush": "#c9b27c",
    "lodgepole": "#1d5c3a",
    "mixed_conifer": "#6aa56b",
    "developed": "#d98c7e",
}


def fig_land(path: Path) -> None:
    teton = "configs/communities/teton_county.yaml"
    cfgs = {
        "Made-up valley town": load_config([teton], [f"landscape.n_residences={HOMES}"]),
        "Jackson": load_config([teton, "configs/communities/jackson.yaml"]),
    }
    f, axes = plt.subplots(1, 2, figsize=(9.5, 5.6))
    for ax, (label, cfg) in zip(axes, cfgs.items(), strict=True):
        x = generate_landscape(cfg.landscape, cfg.fire, seed=12001)
        ax.imshow(
            x.fuel,
            cmap=ListedColormap([FUEL_COLORS[n] for n in FUEL_NAMES]),
            vmin=0,
            vmax=len(FUEL_NAMES) - 1,
            interpolation="nearest",
        )
        road = np.ma.masked_where(~x.road, np.ones(x.shape))
        ax.imshow(road, cmap=ListedColormap(["#ffffff"]), interpolation="nearest")
        ax.scatter(x.struct_rc[:, 1], x.struct_rc[:, 0], s=1.2, color=INK, linewidths=0)
        ax.set_title(label, loc="left", color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    keys = [Patch(color=c, label=n.replace("_", " ").capitalize()) for n, c in FUEL_COLORS.items()]
    keys.append(Patch(color=INK, label="Home or lodging"))
    keys.append(Patch(facecolor="#ffffff", edgecolor=GRAY, label="Road"))
    top = 1 - 0.28 / f.get_figheight()
    f.legend(handles=keys, frameon=False, ncol=8, loc="upper left", bbox_to_anchor=(0.0, top))
    finish(
        f,
        path,
        "The made-up land and Jackson's, 10 km across",
        "North is up. Jackson: USGS, LANDFIRE, US Census and Microsoft building data. "
        "Each dot is a 50 m cell.",
        head=0.6,
    )


def parts(outcomes: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Social cost split into its parts, seed means. Added after the runs (plan: Deviations)."""
    return (
        pl.concat(
            [
                outcomes[k]
                .filter(pl.col("backend").is_in(PAIR))
                .group_by(["backend", "policy"])
                .agg(pl.col(c).mean() for c in PARTS)
                .with_columns(pl.lit(label).alias("setup"))
                for k, label in SETUPS.items()
            ]
        )
        .select(["setup", "backend", "policy", *PARTS])
        .sort(["setup", "backend", "policy"])
    )


def main(src: Path, out: Path) -> None:
    setup()
    out.mkdir(parents=True, exist_ok=True)
    fig_land(out / "land.png")
    outcomes = {k: pl.read_parquet(src / k / "outcomes.parquet") for k in SETUPS}
    per, rest = analyse({k: cube(v, backends=PAIR) for k, v in outcomes.items()})
    answers = pl.concat([baselines(outcomes), rest])
    per.write_csv(out / "jackson_effects.csv", float_precision=4)
    answers.write_csv(out / "jackson_answers.csv", float_precision=4)
    parts(outcomes).write_csv(out / "jackson_parts.csv", float_precision=1)
    fig_effects(per, out / "jackson.png")
    with pl.Config(tbl_rows=150, fmt_str_lengths=60, tbl_width_chars=170, float_precision=2):
        print(answers)
        print(per.filter(pl.col("setup").is_in(["made-up land", "Jackson"])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("runs/grids"))
    ap.add_argument("--out", type=Path, default=Path("analysis/figures/jackson"))
    a = ap.parse_args()
    main(a.src, a.out)
