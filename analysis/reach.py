# %% [markdown]
# # Follow-up: fewer people reached by warnings, and a realistic insurance discount
#
# Exploratory. The questions were written down in `analysis/plan_reach.md` before the runs.
#
#     uv run gye-grid configs/grids/reach.yaml && uv run python analysis/reach.py
#
# **SYNTHETIC GROUND TRUTH.** Says how conclusions move with two placeholders, not what works.

# %%
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis._style import BLUE, GRAY, INK, MUTED, ORANGE, clean, finish, name, setup
from gye_abm.metrics.ranking import ci, cube, tau

PAIR = ["rules", "behavioral_mnl"]
SMALL = "insurance_discount_6"
OWNERS_DS = "ds_share_mean_homeowner"
BOOT = 2000


def analyse(
    df: pl.DataFrame, pts: pl.DataFrame, n_boot: int = BOOT
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(effect of each policy at each level, answers to the plan's three questions)."""
    pts = pts.sort("resident_reach")
    level = pts["resident_reach"].to_numpy()
    cubes = [cube(df.filter(pl.col("variant") == v), backends=PAIR) for v in pts["variant"]]
    pol, seeds = cubes[0].policies, cubes[0].seeds
    if any(c.policies != pol or c.seeds != seeds for c in cubes):
        raise ValueError("levels differ in policies or seeds")
    E = np.stack([c.effects() for c in cubes])  # level, backend, policy
    g = np.random.default_rng(0)
    # one seed draw for every level: a seed is the same people and fires at all of them
    draws = [g.integers(0, len(seeds), len(seeds)) for _ in range(n_boot)]
    B = np.stack([np.stack([c.effects(s) for c in cubes]) for s in draws])

    rows = []
    for i, x in enumerate(level):
        for b, be in enumerate(PAIR):
            for p, po in enumerate(pol):
                lo, hi = ci(B[:, i, b, p])
                rows.append((float(x), be, po, float(E[i, b, p]), lo, hi))
    effects = pl.DataFrame(
        rows, schema=["reach", "backend", "policy", "effect_pct", "ci_lo", "ci_hi"], orient="row"
    )

    out: list[tuple[str, str, str, float, float, float]] = []

    def add(q: str, be: str, what: str, est: float, boot: np.ndarray) -> None:
        out.append((q, be, what, float(est), *ci(boot)))

    # 1. slope of the early-warning effect on reach, per 10 points of reach
    z = (level - level.mean()) / np.sum((level - level.mean()) ** 2) / 10
    w = pol.index("early_warning")
    for b, be in enumerate(PAIR):
        add("1 early warning", be, "mean effect, %", E[:, b, w].mean(), B[:, :, b, w].mean(axis=1))
        add(
            "1 early warning",
            be,
            "change per +10 points of reach",
            z @ E[:, b, w],
            B[:, :, b, w] @ z,
        )

    # 2. do the backends agree on the order? lower against higher half of the levels
    orig = [j for j, p in enumerate(pol) if p != SMALL]
    low, high = np.arange(len(level)) < len(level) // 2, np.arange(len(level)) >= len(level) // 2

    def agree(e: np.ndarray, half: np.ndarray) -> float:
        m = e[half].mean(axis=0)[:, orig]
        return tau(m[0], m[1])

    tl, th = (np.array([agree(x, h) for x in B]) for h in (low, high))
    add("2 ranking", "both", "tau, lower four levels", agree(E, low), tl)
    add("2 ranking", "both", "tau, higher four levels", agree(E, high), th)
    add("2 ranking", "both", "difference", agree(E, high) - agree(E, low), th - tl)

    # 3. the two discounts, over all levels
    ds = [
        cube(df.filter(pl.col("variant") == v), metric=OWNERS_DS, backends=PAIR)
        for v in pts["variant"]
    ]
    D = 100 * np.stack([d.cost[:, 1:] - d.cost[:, :1] for d in ds]).mean(axis=(0, 3))  # b, p, seed
    for p_name in (SMALL, "insurance_discount"):
        j = pol.index(p_name)
        for b, be in enumerate(PAIR):
            add(f"3 {p_name}", be, "social cost, %", E[:, b, j].mean(), B[:, :, b, j].mean(axis=1))
            boot = np.array([D[b, j, s].mean() for s in draws])
            what = "homeowners with defensible space, points"
            add(f"3 {p_name}", be, what, D[b, j].mean(), boot)
    answers = pl.DataFrame(
        out, schema=["question", "backend", "quantity", "estimate", "ci_lo", "ci_hi"], orient="row"
    )
    return effects, answers


# %% Figure
def fig(effects: pl.DataFrame, path: Path) -> None:
    show = {"early_warning": BLUE, "tourist_alerts": ORANGE, "insurance_discount": GRAY}
    f, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
    for ax, be in zip(axes, PAIR, strict=True):
        for p, color in show.items():
            d = effects.filter((pl.col("backend") == be) & (pl.col("policy") == p)).sort("reach")
            x = 100 * d["reach"].to_numpy()
            ax.fill_between(x, d["ci_lo"], d["ci_hi"], color=color, alpha=0.15, lw=0)
            ax.plot(x, d["effect_pct"], color=color, lw=2, marker="o", ms=5, label=name(p))
        ax.axhline(0, color=MUTED, lw=0.8)
        for q, t in ((17, "Gatlinburg"), (65, "Marshall")):
            ax.axvline(q, color=MUTED, lw=0.8, ls=":")
            ax.text(q + 1, 0.02, t, color=MUTED, fontsize=8, transform=ax.get_xaxis_transform())
        ax.set_title(name(be), loc="left", color=INK)
        ax.set_xlabel("Residents reached by a warning, %")
        clean(ax)
    axes[0].set_ylabel("Change in social cost, %")
    axes[1].legend(frameon=False, fontsize=9)
    finish(
        f,
        path,
        "Policy effects as warnings reach more residents",
        "Dry weather, three towns, 40 seeds; bands are 95% intervals. Synthetic ground truth.",
    )


def main(src: Path, out: Path) -> None:
    setup()
    out.mkdir(parents=True, exist_ok=True)
    df = pl.read_parquet(src / "outcomes.parquet")
    effects, answers = analyse(df, pl.read_parquet(src / "variants.parquet"))
    effects.write_csv(out / "reach_effects.csv", float_precision=4)
    answers.write_csv(out / "reach_answers.csv", float_precision=4)
    fig(effects, out / "reach.png")
    with pl.Config(tbl_rows=60, fmt_str_lengths=60, tbl_width_chars=160, float_precision=2):
        print(answers)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("runs/grids/reach"))
    ap.add_argument("--out", type=Path, default=Path("analysis/figures/reach"))
    a = ap.parse_args()
    main(a.src, a.out)
