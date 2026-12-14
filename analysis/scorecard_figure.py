# # The cross-paradigm scorecard as a figure
#
# Reads the scorecard's tables (`make scorecard`, which writes to `runs/scorecard/`, not tracked),
# copies them to `analysis/figures/scorecard/` so they are kept, and draws each decision model's
# outcomes against how human-like it is. Two panels share the x axis (share of the reward gap
# closed, random 0%, best RL 100%): survey signs recovered, and policy effects reproduced.
#
#     uv run python analysis/scorecard_figure.py
#
# Colors carry three paradigms only (hand-set rules, fitted to the survey, trained on reward);
# a scatter cannot keep more hues apart for color-blind readers. Every point is labelled.
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.axes import Axes

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis._style import AQUA, BLUE, GRAY, INK, MUTED, ORANGE, SYNTHETIC, clean, finish, setup

TABLES = ["scorecard.csv", "scorecard.md", "facts.csv", "expectations.csv", "metrics.csv"]
EXTRA = ["human_tradeoff.csv", "human_reward.csv", "human_tradeoff.png"]
X_MIN = -0.6  # rules sit at -208%; drawn at the edge with their value

# group -> (label, colour, marker, filled)
GROUPS: dict[str, tuple[str, str, str, bool]] = {
    "rules": ("Rules", BLUE, "o", True),
    "behavioral_mnl": ("Behavioral (MNL)", ORANGE, "o", True),
    "behavioral_gbt": ("Behavioral (GBT)", ORANGE, "s", True),
    "rl": ("RL", AQUA, "o", True),
    "rl_human_k100": ("human-like, $100", AQUA, "D", False),
    "rl_human_k1000": ("$1k", AQUA, "D", False),
    "rl_human_k3000": ("$3k", AQUA, "D", False),
    "rl_human_k10000": ("$10k", AQUA, "D", False),
    "random": ("Random", GRAY, "o", True),
    "llm": ("LLM (qwen3:4b), 1 seed x 2 yr", GRAY, "^", False),
}
HUMAN = ["rl_human_k100", "rl_human_k1000", "rl_human_k3000", "rl_human_k10000"]


def group_of(backend: str, family: str) -> str:
    return backend if backend.startswith("behavioral") else family


def summarise(sc: pl.DataFrame) -> pl.DataFrame:
    d = sc.filter(pl.col("family") != "truth").with_columns(
        pl.struct("backend", "family")
        .map_elements(lambda r: group_of(r["backend"], r["family"]), return_dtype=pl.String)
        .alias("group"),
        (pl.col("policy_pass") / pl.col("policy_total")).alias("policy_share"),
    )
    cols = ["normative_gap_closed", "signs_match", "policy_pass"]
    return d.group_by("group", maintain_order=True).agg(
        pl.len().alias("seeds"),
        *[pl.col(c).mean().alias(c) for c in cols],
        *[pl.col(c).min().alias(f"{c}_lo") for c in cols],
        *[pl.col(c).max().alias(f"{c}_hi") for c in cols],
        pl.col("signs_checked").first(),
        pl.col("policy_total").first(),
    )


# group -> (dx in points, dy in points, horizontal alignment, label); no entry: no label
OFFSETS: dict[str, tuple[float, float, str, str]] = {
    "rules": (10, -10, "left", ""),
    "behavioral_mnl": (-4, 10, "center", "Behavioral, MNL (circle) and GBT (square)"),
    "rl": (-8, -10, "right", "RL"),
    "rl_human_k100": (9, 0, "left", "human-like, $100"),
    "rl_human_k3000": (9, -9, "left", r"\$1k and \$3k"),
    "rl_human_k10000": (-9, -6, "right", "$10k"),
    "random": (8, 0, "left", "Random"),
    "llm": (9, 0, "left", "LLM (qwen3:4b), 1 seed x 2 yr"),
}


def panel(ax: Axes, s: pl.DataFrame, y: str, total: float, ylabel: str) -> None:
    rows = {r["group"]: r for r in s.iter_rows(named=True)}
    hx = [rows[g]["normative_gap_closed"] for g in HUMAN if g in rows]
    hy = [rows[g][y] for g in HUMAN if g in rows]
    ax.plot(hx, hy, color=AQUA, lw=1.0, zorder=2)
    for g, r in rows.items():
        if r[y] is None or np.isnan(r[y]):
            continue
        label, colour, marker, filled = GROUPS[g]
        x = r["normative_gap_closed"]
        off = x < X_MIN
        xd = X_MIN if off else x
        if r["seeds"] > 1:
            if not off:
                ax.plot(
                    [r["normative_gap_closed_lo"], r["normative_gap_closed_hi"]],
                    [r[y], r[y]],
                    color=colour,
                    lw=1.0,
                    alpha=0.6,
                    zorder=2,
                )
            ax.plot(
                [xd, xd], [r[f"{y}_lo"], r[f"{y}_hi"]], color=colour, lw=1.0, alpha=0.6, zorder=2
            )
        ax.scatter(
            [xd],
            [r[y]],
            s=70 if off else 46,
            marker="<" if off else marker,
            facecolor=colour if filled else "white",
            edgecolor=colour if not filled else "white",
            linewidth=1.6 if not filled else 2.0,
            zorder=3,
        )
        if g not in OFFSETS:
            continue
        dx, dy, ha, text = OFFSETS[g]
        text = f"{label}, {x:.0%}" if off else text
        ax.annotate(
            text,
            (xd, r[y]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=7,
            color=INK,
        )
    ax.axhline(total, color=MUTED, lw=0.8, ls=":")
    ax.set_ylim(0, total * 1.08)
    ax.set_xlim(X_MIN - 0.08, 1.2)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Share of the reward gap closed (random 0%, best RL 100%)", color=MUTED)
    ax.set_ylabel(ylabel)
    clean(ax, "y")


def figure(s: pl.DataFrame, path: Path) -> None:
    signs = float(s["signs_checked"].drop_nulls()[0])
    policies = float(s["policy_total"].drop_nulls()[0])
    f, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    panel(axes[0], s, "signs_match", signs, f"Survey: truth signs recovered, of {signs:.0f}")
    axes[0].set_title("Acts like the survey's people", color=INK)
    axes[0].text(1.19, signs, "truth", ha="right", va="bottom", fontsize=7, color=MUTED)
    panel(axes[1], s, "policy_pass", policies, f"Policy effects reproduced, of {policies:.0f}")
    axes[1].set_title("Responds to policies as the truth does", color=INK)
    handles = [
        plt.Line2D([], [], color=c, marker="o", ls="", ms=6, label=n)
        for n, c in [
            ("Hand-set rules", BLUE),
            ("Fitted to the survey", ORANGE),
            ("Trained on reward", AQUA),
            ("Reference", GRAY),
        ]
    ]
    f.legend(
        handles=handles,
        loc="upper right",
        ncol=4,
        frameon=False,
        fontsize=7.5,
        bbox_to_anchor=(0.99, 0.94),
    )
    finish(
        f,
        path,
        "Each decision model's outcomes against how human-like it is",
        "Scorecard: same world, eval seeds 101-105, 10 years; survey from 3 truth seeds x 1,200 "
        "respondents (human-like RL: 1 truth seed; LLM: 120 respondents, 1 run of 2 years, "
        "no policy axis).\nPoints are means over 3 training seeds where there are several; "
        "bars span them. "
        "Human-like RL is joined in order of penalty strength. Diamonds hollow: human-like RL.\n"
        + SYNTHETIC,
        head=0.55,
    )


def main(src: Path, out: Path) -> None:
    setup()
    out.mkdir(parents=True, exist_ok=True)
    for t in TABLES + EXTRA:
        if (src / t).exists():
            shutil.copyfile(src / t, out / t)
    s = summarise(pl.read_csv(src / "scorecard.csv"))
    s.write_csv(out / "scorecard_by_group.csv", float_precision=4)
    figure(s, out / "scorecard.png")
    with pl.Config(tbl_rows=20, tbl_width_chars=200, float_precision=3):
        print(s.select("group", "seeds", "normative_gap_closed", "signs_match", "policy_pass"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("runs/scorecard"))
    ap.add_argument("--out", type=Path, default=Path("analysis/figures/scorecard"))
    a = ap.parse_args()
    main(a.src, a.out)
