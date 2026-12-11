# %% [markdown]
# # Follow-up: do tourist alerts still come first with other tourists?
#
# Exploratory. The questions were written down in `analysis/plan_tourists.md` before the runs.
#
#     uv run gye-grid configs/grids/tourists.yaml
#     uv run python analysis/tourists.py
#
# **SYNTHETIC GROUND TRUTH.** Says how a conclusion moves with two placeholders, not what works.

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
from gye_abm.metrics.ranking import ci, cube

PAIR = ["rules", "behavioral_mnl"]
ALERTS = "tourist_alerts"
BOOT = 2000


def analyse(
    df: pl.DataFrame, pts: pl.DataFrame, n_boot: int = BOOT
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(one row per setting and backend, answers to the plan's questions)."""
    pts = pts.sort("variant")
    cubes = [cube(df.filter(pl.col("variant") == v), backends=PAIR) for v in pts["variant"]]
    pol, seeds = cubes[0].policies, cubes[0].seeds
    if any(c.policies != pol or c.seeds != seeds for c in cubes):
        raise ValueError("settings differ in policies or seeds")
    g = np.random.default_rng(0)
    draws = [g.integers(0, len(seeds), len(seeds)) for _ in range(n_boot)]
    E = np.stack([c.effects() for c in cubes])  # setting, backend, policy
    B = np.stack([np.stack([c.effects(s) for c in cubes]) for s in draws])  # draw first
    a = pol.index(ALERTS)
    others = [j for j in range(len(pol)) if j != a]

    rows = []
    for i, p in enumerate(pts.iter_rows(named=True)):
        for b, be in enumerate(PAIR):
            # the best rival is picked again in each draw, so the interval allows for the choice
            lead = E[i, b, others].min() - E[i, b, a]
            lo, hi = ci(B[:, i, b][:, others].min(axis=1) - B[:, i, b, a])
            cost = cubes[i].cost[b]  # policy (0 = baseline), world, seed
            rows.append(
                {
                    "variant": p["variant"],
                    "tourist_reach": p["tourist_reach"],
                    "tourist_scale": p["tourist_scale"],
                    "backend": be,
                    "best_policy": pol[int(E[i, b].argmin())],
                    "alerts_rank": int((E[i, b] < E[i, b, a]).sum()) + 1,
                    "alerts_effect_pct": E[i, b, a],
                    "lead_points": lead,
                    "lead_lo": lo,
                    "lead_hi": hi,
                    "break_even_usd": float(cost[0].mean() - cost[a + 1].mean()),
                }
            )
    per = pl.DataFrame(rows)

    n = len(pts)
    out: list[tuple[str, str, str, float, float | None, float | None]] = []
    # per 10 points of reach, and per 10 points of the default number of tourists
    x = np.column_stack([np.ones(n), pts["tourist_reach"] * 10, pts["tourist_scale"] * 10])
    fit = np.linalg.pinv(x)
    d, k = pol.index("insurance_discount"), pol.index("code")
    for b, be in enumerate(PAIR):
        t = per.filter(pl.col("backend") == be)
        first = int((t["best_policy"] == ALERTS).sum())
        out.append(("1 alerts first", be, f"settings of {n}", first, None, None))
        clear = int((t["lead_lo"] > 0).sum())
        out.append(("1 alerts first", be, "of those, lead is clear", clear, None, None))
        out.append(("1 alerts first", be, "share of settings", first / n, None, None))
        for j, what in ((1, "tourist reach"), (2, "tourist numbers")):
            lo, hi = ci(B[:, :, b, a] @ fit[j])
            est = float(fit[j] @ E[:, b, a])
            out.append(("2 alerts' effect", be, f"points per +10 points of {what}", est, lo, hi))
        u = t["break_even_usd"].to_numpy()
        out.append(("3 break-even, $", be, "median (lowest, highest)", np.median(u), *(
            float(u.min()), float(u.max())
        )))  # fmt: skip
    both = int(((E[:, 0, d] < E[:, 0, k]) & (E[:, 1, d] > E[:, 1, k])).sum())
    out.append(("4 money vs mandate", "both", f"discount/code reversed, of {n}", both, None, None))
    cols = ["question", "backend", "quantity", "estimate", "lo", "hi"]
    types = dict.fromkeys(cols[:3], pl.String) | dict.fromkeys(cols[3:], pl.Float64)
    return per, pl.DataFrame(out, schema=types, orient="row")


# %% Figure
def fig(per: pl.DataFrame, path: Path) -> None:
    f, axes = plt.subplots(1, 2, figsize=(9.5, 4.4), sharey=True, sharex=True)
    for ax, be in zip(axes, PAIR, strict=True):
        t = per.filter(pl.col("backend") == be)
        for won, color in ((True, BLUE), (False, GRAY)):
            s = t.filter((pl.col("best_policy") == ALERTS) == won)
            if not s.height:
                continue
            x = 100 * (1 - (1 - s["tourist_reach"].to_numpy()) ** 3)
            y = 100 * s["tourist_scale"].to_numpy()
            ax.scatter(x, y, s=70, color=color, zorder=3)
            for xi, yi, e in zip(x, y, s["alerts_effect_pct"], strict=True):
                text = f"{abs(e):.0f}%" if round(e) == 0 else f"−{-e:.0f}%"
                ax.annotate(text, (xi, yi), (0, 7), textcoords="offset points", fontsize=8,
                            color=INK, ha="center")  # fmt: skip
        rivals = t.filter(pl.col("best_policy") != ALERTS)["best_policy"].unique(
            maintain_order=True
        )
        best = " or ".join(name(r).lower() for r in rivals)
        ax.set_title(
            f"{name(be)}" + (f"; gray: {best} is best" if best else ""), loc="left", color=INK
        )
        ax.set_xlabel("Tourists who hear at least one warning level, %")
        ax.set_xlim(0, 104)
        ax.set_ylim(0, 108)
        clean(ax)
    axes[0].set_ylabel("Tourists, % of the default number")
    finish(
        f,
        path,
        "Where tourist alerts are the best policy",
        "Each point is one setting. Blue: alerts cut social cost most. "
        "Label: the alerts' effect.\nDry weather, three towns, 24 seeds. Alerts are free here. "
        "Synthetic ground truth.",
    )


def main(src: Path, out: Path) -> None:
    setup()
    out.mkdir(parents=True, exist_ok=True)
    per, answers = analyse(
        pl.read_parquet(src / "outcomes.parquet"), pl.read_parquet(src / "variants.parquet")
    )
    per.write_csv(out / "tourists_settings.csv", float_precision=4)
    answers.write_csv(out / "tourists_answers.csv", float_precision=4)
    fig(per, out / "tourists.png")
    with pl.Config(tbl_rows=60, fmt_str_lengths=60, tbl_width_chars=160, float_precision=2):
        print(answers)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("runs/grids/tourists"))
    ap.add_argument("--out", type=Path, default=Path("analysis/figures/tourists"))
    a = ap.parse_args()
    main(a.src, a.out)
