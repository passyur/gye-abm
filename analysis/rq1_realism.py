# %% [markdown]
# # RQ1: how closely does each backend match people?
#
# "People" are the synthetic survey's hidden decision model, so this tests whether the
# pipeline works and who recovers known patterns. **It cannot show that any backend is
# realistic.** Open this file as a notebook (VS Code, or Jupytext), or run it:
#
#     uv run python analysis/rq1_realism.py
#
# Reads the scorecard's survey axis (`runs/scorecard`, made by `make scorecard`).

# %%
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis._style import BLUE, GRAY, INK, SEQ, SYNTHETIC, clean, finish, name, setup
from gye_abm.config import STYLIZED_FACTS

ORDER = ["truth", "behavioral_mnl", "behavioral_gbt", "rl_human", "rules", "llm_qwen3_4b",
         "rl", "random"]  # fmt: skip
FACTS = {
    "experience": "Past fire raises\nprotection",
    "renters_mitigate_less": "Renters\nprotect less",
    "tourists_later_worse_routes": "Tourists later,\nworse routes",
    "social_influence": "Neighbors\nmatter",
    "cost_income_subsidy": "Cost matters,\nsubsidy helps",
    "vivid_cues_shrink_delay": "Flames cut\nwaiting",
}
METRICS = ["signs_match", "signs_checked", "jsd_event_choice", "jsd_mitigation_year",
           "wasserstein_delay_min", "respondents"]  # fmt: skip


def group(backend: pl.Expr) -> pl.Expr:
    """Training seeds of one kind of policy count as one backend."""
    return (
        pl.when(backend.str.starts_with("rl_human_k10000"))
        .then(pl.lit("rl_human"))
        .when(backend.str.contains(r"^rl_s\d$"))
        .then(pl.lit("rl"))
        .otherwise(backend)
        .alias("group")
    )


def load(src: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    m = pl.read_csv(src / "metrics.csv", infer_schema_length=None).filter(
        (pl.col("axis") == "survey") & pl.col("metric").is_in(METRICS)
    )
    # truth seed 0 only: rl_human learned to imitate that population and no other
    m = m.filter(pl.col("seed") == 0).with_columns(group(pl.col("backend")))
    f = pl.read_csv(src / "facts.csv", infer_schema_length=None)
    f = f.filter(pl.col("seed") == 0).with_columns(group(pl.col("backend")))
    table = (
        m.group_by("group", "metric", maintain_order=True)
        .agg(pl.col("value").mean())
        .pivot(on="metric", index="group", values="value")
        .sort("group")
    )
    shares = f.group_by("group", "fact", maintain_order=True).agg(
        (pl.col("status") == "pass").mean().alias("share")
    )
    return table.filter(pl.col("group").is_in(ORDER)), shares.filter(pl.col("group").is_in(ORDER))


def figure(table: pl.DataFrame, facts: pl.DataFrame, path: Path) -> None:
    rows = [g for g in ORDER if g in set(table["group"])]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.5), width_ratios=[3, 1.5], sharey=True)
    lookup = {(g, k): v for g, k, v in facts.select("group", "fact", "share").iter_rows()}
    M = np.array([[lookup.get((g, k), np.nan) for k in STYLIZED_FACTS] for g in rows])
    n = dict(table.select("group", "respondents").iter_rows())
    small = [n[g] < n["truth"] for g in rows]
    M[small] = np.nan  # too few respondents to tell a missing pattern from noise
    a.set_facecolor("#f4f3f0")
    a.imshow(np.ma.masked_invalid(M), cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(M):
        word = "?" if np.isnan(v) else "yes" if v == 1 else "no" if v == 0 else f"{v:.0%}"
        a.text(
            j, i, word, ha="center", va="center", color="white" if v > 0.6 else INK, fontsize=7.5
        )
    a.set_xticks(range(len(STYLIZED_FACTS)), [FACTS[k] for k in STYLIZED_FACTS], fontsize=6.5)
    a.set_yticks(range(len(rows)), [name(g) for g in rows])
    a.set_title("Known pattern clearly shown?")
    clean(a, grid=None)
    a.set_xticks(np.arange(len(STYLIZED_FACTS) - 1) + 0.5, minor=True)
    a.set_yticks(np.arange(len(rows) - 1) + 0.5, minor=True)
    a.grid(which="minor", color="white", lw=2)
    a.tick_params(which="minor", length=0)
    s = dict(table.select("group", "signs_match").iter_rows())
    vals = [s[g] for g in rows]
    b.barh(range(len(rows)), vals, height=0.6, color=[GRAY if g == "truth" else BLUE for g in rows])
    for i, v in enumerate(vals):
        b.text(v + 0.5, i, f"{v:.0f}" if v == int(v) else f"{v:.1f}", va="center", fontsize=7.5)
    b.set_xlim(0, 32)
    b.set_xticks([0, 7, 14, 21, 28])
    b.set_title("Effects the right way, of 28")
    clean(b)
    b.tick_params(axis="y", which="both", length=0)
    few = [f"{name(g)}: {n[g]:.0f} respondents" for g in rows if n[g] < n["truth"]]
    note = f"{SYNTHETIC} {n['truth']:.0f} held-out respondents, truth seed 0. 14 of 28 is chance."
    if few:
        note += f"\n{'; '.join(few)}, too few to judge the patterns (?)."
    finish(fig, path, "Which known survey patterns each backend reproduces", note)


# %%
def main(src: Path = Path("runs/scorecard"), out: Path = Path("analysis/figures/m8")) -> None:
    setup()
    table, facts = load(src)
    out.mkdir(parents=True, exist_ok=True)
    wide = facts.pivot(on="fact", index="group", values="share")
    table.join(wide, on="group").sort(
        pl.col("group").replace_strict({g: i for i, g in enumerate(ORDER)})
    ).write_csv(out / "rq1_survey.csv")
    figure(table, facts, out / "rq1_survey_patterns.png")


if __name__ == "__main__":
    main()
