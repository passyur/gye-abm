"""What does acting like people cost? Human-regularised RL across penalty strengths.

    uv run python analysis/human_tradeoff.py                 # about two minutes
    uv run python analysis/human_tradeoff.py --seeds 10

Puts the ``rl_human_k*`` policies between their two end points: plain RL (no
penalty) and the behavioral model (infinite penalty).

* **Reward** comes from fresh runs here: every policy on the same world seeds, so
  differences are paired. The scorecard's 5 seeds are too few for the behavioral
  model, whose reward hangs on rare, very costly harm.
* **Survey and policy axes** come from the scorecard (run ``make scorecard``
  first). Survey scores use only the truth seeds the ``rl_human`` policies were
  scored on, for the reference lines too: each truth seed is a different population.

Writes to ``{out}``: ``human_tradeoff.csv`` (one row per strength, mean and sd
across training seeds), ``human_reward.csv`` (one row per policy, paired gain over
the behavioral model with a 95% bootstrap interval, reward by component) and
``human_tradeoff.png``.

SYNTHETIC GROUND TRUTH: "like people" means like the behavioral model fitted to
the synthetic survey.
"""

from __future__ import annotations

import argparse
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.ticker import MaxNLocator

from gye_abm.metrics.reward import COMPONENTS
from gye_abm.metrics.scorecard import ScorecardConfig, _world_cfg, load_scorecard_config

ANCHOR = "behavioral_mnl"
PANELS = (
    ("gap_closed", "Reward gap closed (0 = random, 1 = plain RL)"),
    ("signs_match", "Survey signs recovered (of 28)"),
    ("jsd_event_choice", "Distance from people's fire choices (JSD)"),
    ("expectations_pass", "Policy effects reproduced (of 10)"),
)
SURVEY = (
    "facts_pass",
    "signs_match",
    "jsd_event_choice",
    "jsd_mitigation_year",
    "wasserstein_delay_min",
)
ACCENT, INK, MUTED, GRID = "#2a78d6", "#1f1f1e", "#6b6a66", "#e6e5e1"


def strength(family: str) -> float | None:
    m = re.fullmatch(r"rl_human_k(\d+)", family)
    return float(m.group(1)) if m else None


def _run(job: tuple[str, list[str], ScorecardConfig, int]) -> dict[str, object]:
    from gye_abm.backends import make_backend
    from gye_abm.model import GYEModel

    label, overrides, sc, seed = job
    cfg = _world_cfg(sc.world, overrides, seed, sc.world.years)
    model = GYEModel(cfg, backend=make_backend(cfg))
    model.run()
    s = model.recorder.summary()
    y = pl.DataFrame(model.recorder.yearly, infer_schema_length=None)
    # components in the same $ per household-year as the total
    per = s["reward_per_household_year"] / s["reward_total"] if s["reward_total"] else 0.0
    return {
        "backend": label,
        "seed": seed,
        "reward": s["reward_per_household_year"],
        **{c: float(y[f"reward_{c}"].sum()) * per for c in COMPONENTS},
        "harm_per_year": s["harm_proxy"] / sc.world.years,
        "homes_lost_per_year": s["structures_destroyed_per_year"],
        "timely_share": s["timely_share"],
        "ds_share": s["ds_share_mean"],
    }


def paired_ci(diff: np.ndarray, n_boot: int = 10_000) -> tuple[float, float]:
    g = np.random.default_rng(0)
    b = diff[g.integers(0, len(diff), (n_boot, len(diff)))].mean(axis=1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-c", "--config", default="configs/scorecard/default.yaml")
    ap.add_argument("--out", type=Path, default=Path("runs/scorecard"))
    ap.add_argument("--seeds", type=int, default=30, help="Paired world seeds.")
    ap.add_argument("--first-seed", type=int, default=201, help="Never used in training.")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    args = ap.parse_args()
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")

    sc = load_scorecard_config(args.config)
    human = {lb: k for lb, s in sc.backends.items() if (k := strength(s.family)) is not None}
    plain = [lb for lb, s in sc.backends.items() if s.family == sc.normative_ceiling]
    labels = [sc.normative_floor, *plain, *human, ANCHOR]

    # ------------------------------------------------------------- reward
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    jobs = [(lb, sc.backends[lb].overrides, sc, s) for lb in labels for s in seeds]
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        runs = pl.DataFrame(list(ex.map(_run, jobs, chunksize=4)), infer_schema_length=None)
    mean = runs.group_by("backend").mean().drop("seed")
    r = dict(zip(mean["backend"], mean["reward"], strict=True))
    floor, ceiling = r[sc.normative_floor], float(np.mean([r[lb] for lb in plain]))
    by_seed = {
        lb: runs.filter(pl.col("backend") == lb).sort("seed")["reward"].to_numpy() for lb in labels
    }
    ci = {lb: paired_ci(by_seed[lb] - by_seed[ANCHOR]) for lb in labels if lb != ANCHOR}
    order = {lb: i for i, lb in enumerate(labels)}
    reward = (
        mean.with_columns(
            ((pl.col("reward") - floor) / (ceiling - floor)).alias("gap_closed"),
            (pl.col("reward") - r[ANCHOR]).alias("gain_over_behavioral"),
            pl.Series("gain_lo", [ci.get(b, (None, None))[0] for b in mean["backend"]]),
            pl.Series("gain_hi", [ci.get(b, (None, None))[1] for b in mean["backend"]]),
            pl.lit(args.seeds).alias("world_seeds"),
        )
        .sort(pl.col("backend").replace_strict(order))
        .select("backend", pl.exclude("backend"))
    )
    reward.write_csv(args.out / "human_reward.csv")

    # ---------------------------------------------------- survey and policy axes
    m = pl.read_csv(args.out / "metrics.csv", infer_schema_length=None)
    survey = m.filter((pl.col("axis") == "survey") & pl.col("metric").is_in(list(SURVEY)))
    shared = survey.filter(pl.col("backend").is_in(list(human)))["seed"].unique().to_list()
    if not shared:
        raise SystemExit("no rl_human_k* survey scores: run `make scorecard` first")
    scores = pl.concat(
        [
            survey.filter(pl.col("seed").is_in(shared)),
            m.filter((pl.col("axis") == "policy") & (pl.col("metric") == "expectations_pass")),
        ]
    )
    wide = reward.join(
        scores.group_by("backend", "metric")
        .agg(pl.col("value").mean())
        .pivot(on="metric", index="backend", values="value"),
        on="backend",
        how="left",
    ).with_columns(pl.col("backend").replace_strict(human, default=None).alias("kl_dollars"))
    groups = {
        "plain RL": wide.filter(pl.col("backend").is_in(plain)),
        **{
            f"rl_human ${k:,.0f}": wide.filter(pl.col("kl_dollars") == k)
            for k in sorted(set(human.values()))
        },
        "behavioral model": wide.filter(pl.col("backend") == ANCHOR),
    }
    cols = [
        "reward",
        "gap_closed",
        "expectations_pass",
        *SURVEY,
        "harm_per_year",
        "homes_lost_per_year",
        "timely_share",
        "ds_share",
        *COMPONENTS,
    ]
    table = pl.concat(
        [
            d.select(
                pl.lit(name).alias("policy"),
                pl.len().alias("training_seeds"),
                *[f(c) for c in cols for f in (_mean, _sd)],
            )
            for name, d in groups.items()
        ]
    )
    table.write_csv(args.out / "human_tradeoff.csv")

    plot(wide, groups, args.out / "human_tradeoff.png")
    pl.Config.set_tbl_cols(40).set_tbl_rows(40).set_tbl_width_chars(250)
    pl.Config.set_tbl_hide_column_data_types(True).set_float_precision(3)
    print(f"survey scores on truth seed(s) {sorted(shared)}; reward on {args.seeds} world seeds")
    print(table.select(pl.exclude("^.*_sd$")))
    print(reward)


def plot(wide: pl.DataFrame, groups: dict[str, pl.DataFrame], path: Path) -> None:
    human = wide.filter(pl.col("kl_dollars").is_not_null()).sort("kl_dollars")
    ks = human["kl_dollars"].unique().sort().to_list()
    plt.rcParams.update({"font.size": 8, "font.family": "sans-serif", "text.color": INK})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), sharex=True)
    for ax, (col, title) in zip(axes.flat, PANELS, strict=True):
        for name, style in (("plain RL", "--"), ("behavioral model", ":")):
            v = groups[name][col].mean()
            if v is not None:
                ax.axhline(v, color=MUTED, lw=1.2, ls=style, label=name, zorder=1)
        means = [human.filter(pl.col("kl_dollars") == k)[col].mean() for k in ks]
        ax.plot(ks, means, color=ACCENT, lw=2, zorder=2, label="rl_human, mean")
        ax.scatter(
            human["kl_dollars"],
            human[col],
            s=34,
            color=ACCENT,
            edgecolor="white",
            lw=1,
            zorder=3,
            label="rl_human, one training seed",
        )
        ax.set_xscale("log")
        ax.set_xticks(ks, [f"${k:,.0f}" for k in ks])
        ax.minorticks_off()
        ax.set_title(title, loc="left", fontsize=8.5, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.margins(y=0.12)
        if "(of " in title:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    for ax in axes[1]:
        ax.set_xlabel("Penalty per nat of departure from people", color=MUTED)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=4, frameon=False)
    fig.suptitle(
        "Human-regularised RL by penalty strength", x=0.015, ha="left", fontsize=11, color=INK
    )
    fig.text(
        0.015,
        0.012,
        '"People" = the behavioral model fitted to a synthetic survey, not real residents. '
        "Plain RL was not trained on the policies.",
        color=MUTED,
        fontsize=7.5,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    fig.savefig(path, dpi=180)


def _mean(c: str) -> pl.Expr:
    return pl.col(c).cast(pl.Float64).mean().alias(c)


def _sd(c: str) -> pl.Expr:
    return pl.col(c).cast(pl.Float64).std().alias(f"{c}_sd")


if __name__ == "__main__":
    main()
