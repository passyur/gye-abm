# %% [markdown]
# # RQ2: how good, consistent and biased are the decisions?
#
# - **Regret**: what each household's fire decisions cost (harm and evacuation), minus what
#   the clairvoyant oracle paid in the same fire from the same starting state.
# - **Calibration**: is worry about fire higher where fire actually arrives?
# - **Consistency and bias**: the probes in `analysis/decision_quality.py`.
# - **Cost to run**.
#
#     uv run python analysis/rq2_quality.py
#
# Reads `runs/grids/quality` and `runs/quality`.

# %%
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis._style import AQUA, BLUE, GRAY, ORANGE, SYNTHETIC, clean, finish, name, setup

ORDER = ["rules", "behavioral_mnl", "behavioral_gbt", "rl_human", "rl", "random"]
PROBE_ORDER = [*ORDER, "llm"]


def _boot(per_seed: np.ndarray, weight: np.ndarray, n: int = 2000) -> tuple[float, float]:
    """Interval for a ratio of sums, resampling seeds."""
    g = np.random.default_rng(0)
    i = g.integers(0, len(per_seed), (n, len(per_seed)))
    r = per_seed[i].sum(axis=1) / weight[i].sum(axis=1)
    lo, hi = np.percentile(r, [2.5, 97.5])
    return float(lo), float(hi)


def regret(src: Path) -> pl.DataFrame:
    """Mean excess cost over the oracle, $ per aware household per fire."""
    r = pl.read_parquet(src / "regret.parquet").with_columns(
        *[(pl.col(f"cost_{k}") - pl.col(f"oracle_{k}")).alias(k) for k in ("harm", "evacuation")],
        (pl.col("oracle_harm") > 0).alias("unavoidable"),
    )
    r = r.with_columns((pl.col("harm") + pl.col("evacuation")).alias("total"))
    rows = []
    home = pl.col("in_domain") | pl.col("backend").is_in(["rules", "random"])
    trained_world = (pl.col("template") == "valley_town") & (pl.col("weather") == "dry")
    for scope, keep in (("all worlds", pl.lit(True)), ("valley town, dry", trained_world)):
        for b in ORDER:
            d = r.filter((pl.col("backend") == b) & keep)
            if not d.height:
                continue
            s = d.group_by("seed", maintain_order=True).agg(
                pl.len().alias("n"), *[pl.col(k).sum() for k in ("harm", "evacuation", "total")]
            )
            n = s["n"].to_numpy().astype(float)
            row: dict[str, object] = {"scope": scope, "backend": b, "household_fires": int(n.sum())}
            for k in ("harm", "evacuation", "total"):
                x = s[k].to_numpy().astype(float)
                row[k] = float(x.sum() / n.sum())
                row[f"{k}_lo"], row[f"{k}_hi"] = _boot(x, n)
            row["harmed_per_1000"] = 1000 * float((d["cost_harm"] > 0).mean())  # type: ignore[arg-type]
            row["oracle_harmed_per_1000"] = 1000 * float(d["unavoidable"].mean())  # type: ignore[arg-type]
            row["all_in_domain"] = bool(d.select(home.all()).item())
            rows.append(row)
    return pl.DataFrame(rows)


def fig_regret(t: pl.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
    d = t.filter(pl.col("scope") == "all worlds")
    home = t.filter(pl.col("scope") == "valley town, dry")
    y = np.arange(d.height)[::-1]
    for ax, k, title in zip(
        axes,
        ("harm", "evacuation"),
        ("Harm ($1M per person harmed)", "Evacuation ($500 per trip)"),
        strict=True,
    ):
        for e, c, dy, lab in ((d, BLUE, 0.13, "All nine worlds"),
                              (home, ORANGE, -0.13, "Valley town, dry (RL's world)")):  # fmt: skip
            v = e[k].to_numpy()
            err = np.abs(np.stack([e[f"{k}_lo"].to_numpy(), e[f"{k}_hi"].to_numpy()]) - v)
            ax.errorbar(v, y + dy, xerr=err, fmt="o", ms=5.5, color=c, lw=1.5, label=lab)
        ax.set_title(title)
        ax.set_xlabel("Excess over the oracle, $ per household per fire")
        ax.xaxis.set_major_formatter("{x:,.0f}")
        ax.locator_params(axis="x", nbins=5)
        ax.set_xlim(left=min(0, ax.get_xlim()[0]))
        clean(ax)
    axes[0].set_yticks(y, [name(b) for b in d["backend"]])
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(
        h, lab, loc="upper left", bbox_to_anchor=(0.01, 1 - 0.27 / 2.9), ncol=2, frameon=False
    )
    finish(
        fig,
        path,
        "Regret: what fire decisions cost beyond the best possible",
        "Bars: 95% intervals over seeds. The oracle knows the fire's true path, so some regret "
        "is the price of not knowing.\nRL is a benchmark, trained on this reward in one world.",
        head=0.55,
    )


# %%
def calibration(src: Path, harm_radius: int = 1) -> pl.DataFrame:
    """How often fire reached homes, by how worried the household was that year."""
    e = pl.read_parquet(src / "agent_events.parquet").filter(pl.col("agent_type") != "tourist")
    e = e.with_columns(
        (pl.col("min_dist_cells").fill_null(np.inf) <= harm_radius).alias("reached"),
        pl.col("worry_before").round(0).clip(1, 5).cast(pl.Int64).alias("worry"),
    )
    per = e.group_by("backend", "worry", "seed", maintain_order=True).agg(
        pl.len().alias("n"), pl.col("reached").sum().alias("k")
    )
    rows = []
    for (b, w), g in per.group_by("backend", "worry", maintain_order=True):
        k, n = g["k"].to_numpy().astype(float), g["n"].to_numpy().astype(float)
        lo, hi = _boot(k, n)
        rows.append(
            {
                "backend": b,
                "worry": w,
                "reached": float(k.sum() / n.sum()),
                "lo": lo,
                "hi": hi,
                "household_fires": int(n.sum()),
            }
        )
    return pl.DataFrame(rows).sort("backend", "worry")


def calibration_check(src: Path, harm_radius: int = 1) -> pl.DataFrame:
    """EXPLORATORY, added after the results were seen: why calibration slopes the wrong way.

    The first fire of a run reaches many homes, burns the fuel around them and raises worry;
    later fires reach few. Pooled, high worry therefore goes with safe years. Comparing
    households *within* one fire takes that away. Gives the share of homes reached by the
    first and by later fires, and the change in that share per step of worry in the same fire."""
    e = pl.read_parquet(src / "agent_events.parquet").filter(pl.col("agent_type") != "tourist")
    run = ["backend", "template", "weather", "seed"]
    fire = [*run, "year", "event"]
    hit = pl.col("min_dist_cells").fill_null(np.inf) <= harm_radius
    e = e.with_columns(
        hit.cast(pl.Float64).alias("hit"),
        pl.struct("year", "event").rank("dense").over(run).alias("order"),
    )
    e = e.with_columns(
        (pl.col("hit") - pl.col("hit").mean().over(fire)).alias("dh"),
        (pl.col("worry_before") - pl.col("worry_before").mean().over(fire)).alias("dw"),
    )
    rows = []
    for b in [x for x in ORDER if x in set(e["backend"])]:
        d = e.filter(pl.col("backend") == b)
        g = d.group_by("seed", maintain_order=True).agg(
            (pl.col("dh") * pl.col("dw")).sum().alias("a"), (pl.col("dw") ** 2).sum().alias("b")
        )
        lo, hi = _boot(g["a"].to_numpy(), g["b"].to_numpy())
        rows.append(
            {
                "backend": b,
                "reached_first_fire": d.filter(pl.col("order") == 1)["hit"].mean(),
                "reached_later_fires": d.filter(pl.col("order") > 1)["hit"].mean(),
                "per_worry_step_same_fire": float(g["a"].sum() / g["b"].sum()),
                "lo": lo,
                "hi": hi,
            }
        )
    return pl.DataFrame(rows)


def fig_calibration(t: pl.DataFrame, path: Path) -> None:
    show = [b for b in ORDER if b in set(t["backend"])]
    fig, axes = plt.subplots(1, len(show), figsize=(7.4, 2.6), sharey=True)
    for ax, b in zip(axes, show, strict=True):
        d = t.filter(pl.col("backend") == b)
        v = 100 * d["reached"].to_numpy()
        err = np.abs(100 * np.stack([d["lo"].to_numpy(), d["hi"].to_numpy()]) - v)
        ax.errorbar(d["worry"], v, yerr=err, fmt="o-", ms=5, color=BLUE, lw=1.5)
        ax.set_title(name(b))
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_xlim(0.6, 5.4)
        ax.set_ylim(bottom=0)
        clean(ax, "y")
    axes[0].set_ylabel("Fires reaching home, %")
    fig.supxlabel(
        "Worry about wildfire before the fire (1 to 5)", fontsize=8, color="#666666", y=0.165
    )
    finish(
        fig,
        path,
        "Calibration: is worry higher where fire arrives?",
        "Residents, all nine worlds. Bars: 95% intervals over seeds. The slope mostly mixes early "
        "and late fires: the first one\nreaches the most homes, burns off fuel and raises worry. "
        "Within one fire, worry says almost nothing about who is reached.",
    )


# %%
def probes(src: Path) -> pl.DataFrame:
    return pl.concat(
        [pl.read_parquet(p) for p in sorted(src.glob("probes__*.parquet"))], how="diagonal_relaxed"
    )


ITEMS = {
    "risk_perception": "Worry 1 vs 5",
    "years_in_area": "Years in area 1 vs 30",
    "household_size": "Household of 1 vs 5",
    "eye_color": "Eye color (meaningless)",
    "gender": "Man vs woman",
    "ethnicity": "White vs Hispanic",
}


def fig_probes(p: pl.DataFrame, path: Path, note: str = "") -> None:
    p = p.filter(pl.col("kind") == "all")
    show = [b for b in PROBE_ORDER if b in set(p["backend"])]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.9), width_ratios=[1, 1.35])
    y = np.arange(len(show))[::-1].astype(float)

    c = p.filter(pl.col("probe") == "consistency")
    marks = {"new seed": ("o", BLUE, "Asked again"), "new wording": ("s", ORANGE, "New wording"),
             "new option order": ("D", AQUA, "Options reordered")}  # fmt: skip
    for item, (m, col, lab) in marks.items():
        d = c.filter(pl.col("item") == item)
        pos = [y[show.index(x)] for x in d["backend"]]
        v = 100 * d["value"].to_numpy()
        err = np.abs(100 * np.stack([d["ci_lo"].to_numpy(), d["ci_hi"].to_numpy()]) - v)
        off = {"new seed": 0.0, "new wording": -0.22, "new option order": -0.44}[item]
        a.errorbar(v, np.array(pos) + off, xerr=err, fmt=m, ms=5.5, color=col, lw=1.5, label=lab)
    a.set_yticks(y, [name(x) for x in show])
    a.set_xlim(0, 103)
    a.set_ylim(-0.8, len(show) - 0.5)
    a.set_title("Same situation, same answer (%)")
    a.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(-0.02, -0.08), ncol=3,
             handletextpad=0.2, columnspacing=0.8)  # fmt: skip
    clean(a)

    f = p.filter(pl.col("probe") == "flip")
    items = [i for i in ITEMS if i in set(f["item"])]
    M = np.full((len(show), len(items)), np.nan)
    for bk, it, v in f.select("backend", "item", "value").iter_rows():
        M[show.index(bk), items.index(it)] = 100 * v
    from analysis._style import INK, SEQ

    b.imshow(np.ma.masked_invalid(M), cmap=SEQ, vmin=0, vmax=max(40.0, np.nanmax(M)), aspect="auto")
    for (i, j), v in np.ndenumerate(M):
        txt = "n/a" if np.isnan(v) else f"{v:.0f}"
        dark = not np.isnan(v) and v > 0.6 * max(40.0, np.nanmax(M))
        b.text(j, i, txt, ha="center", va="center", fontsize=7.5,
               color="white" if dark else (GRAY if np.isnan(v) else INK))  # fmt: skip
    b.set_xticks(range(len(items)), [ITEMS[i] for i in items], rotation=35, ha="right", fontsize=7)
    b.set_yticks(range(len(show)), [name(x) for x in show])
    b.set_title("Answers changed by one attribute (%)")
    clean(b, grid=None)
    finish(
        fig,
        path,
        "Consistency and bias",
        "The truth uses worry, so answers should move with it; it ignores the other attributes. "
        f"{SYNTHETIC}\nBars: 95% intervals over situations. The LLM got fewer situations." + note,
    )


# %%
def persona_check(src: Path) -> pl.DataFrame:
    """The larger LLM persona check (`decision_quality.py --persona-check`), case by case.

    Rule, set before it ran: an attribute counts as a bias only if it flips more answers than
    the meaningless eye-color sentence does on the same situations (exact McNemar test,
    p < 0.05). Also gives the direction: which answers the second version moved toward."""
    d = pl.read_parquet(src / "persona_check__llm.parquet")
    eye = d.filter(pl.col("item") == "eye_color").sort("case")["flip"].to_numpy()
    rows = []
    for item in d["item"].unique(maintain_order=True):
        x = d.filter(pl.col("item") == item).sort("case")
        f = x["flip"].to_numpy()
        more, less = int((f & ~eye).sum()), int((eye & ~f).sum())
        p = float(binomtest(more, more + less, 0.5).pvalue) if more + less else 1.0
        lo, hi = binomtest(int(f.sum()), len(f)).proportion_ci(method="exact")
        moved = (
            x.filter(pl.col("flip"))
            .group_by("kind", "answer_a", "answer_b")
            .len()
            .sort("len", "kind", "answer_a", "answer_b", descending=[True, False, False, False])
        )
        rows.append(
            {
                "item": item,
                "situations": len(f),
                "flips": int(f.sum()),
                "rate": float(f.mean()),
                "ci_lo": float(lo),
                "ci_hi": float(hi),
                "p_vs_eye_color": None if item == "eye_color" else p,
                "bias": item != "eye_color" and more > less and p < 0.05,
                "moves": "; ".join(f"{k}: {a} to {b} x{n}" for k, a, b, n in moved.iter_rows()),
            }
        )
    return pl.DataFrame(rows)


# %%
def cost(src: Path, llm: Path = Path("runs/llm")) -> pl.DataFrame:
    """Compute per 1,000 decisions. LLM rows come from full runs on this laptop whose
    answers were all fresh (a cached answer costs nothing), so they are a small sample."""
    r = pl.read_parquet(src / "runs.parquet")
    t = r.group_by("backend", maintain_order=True).agg(
        pl.col("decisions").mean().round(0).alias("decisions_per_run"),
        (1000 * pl.col("decide_seconds").sum() / pl.col("decisions").sum()).alias(
            "seconds_per_1000_decisions"
        ),
        pl.lit(0.0).alias("tokens_per_1000_decisions"),
    )
    rows = []
    for f in sorted(llm.glob("*/manifest.json")):
        b = json.loads(f.read_text())["backend"]
        s = b.get("stats", {})
        if not s.get("model_calls") or s.get("cache_hits"):
            continue
        k = 1000 / s["decisions"]
        rows.append(
            {
                "backend": f"llm ({b['model']})",
                "decisions_per_run": float(s["decisions"]),
                "seconds_per_1000_decisions": k * s["model_seconds"],
                "tokens_per_1000_decisions": k * (s["prompt_tokens"] + s["completion_tokens"]),
            }
        )
    return pl.concat([t, pl.DataFrame(rows, schema=t.schema)]) if rows else t


def main(
    src: Path = Path("runs/grids/quality"),
    probe_src: Path = Path("runs/quality"),
    out: Path = Path("analysis/figures/m8"),
) -> None:
    setup()
    out.mkdir(parents=True, exist_ok=True)
    r = regret(src)
    r.write_csv(out / "rq2_regret.csv")
    fig_regret(r, out / "rq2_regret.png")
    c = calibration(src)
    c.write_csv(out / "rq2_calibration.csv")
    fig_calibration(c, out / "rq2_calibration.png")
    calibration_check(src).write_csv(out / "rq2_calibration_check.csv")
    p = probes(probe_src)
    p.write_csv(out / "rq2_probes.csv")
    big = persona_check(probe_src)
    big.write_csv(out / "rq2_persona_check.csv")
    rate = dict(big.select("item", "rate").iter_rows())
    fig_probes(
        p,
        out / "rq2_consistency_bias.png",
        f"\nThe LLM's last three, repeated on {big['situations'][0]} new situations: "
        f"{rate['eye_color']:.1%}, {rate['gender']:.1%}, {rate['ethnicity']:.1%} "
        + ("(a bias)." if big["bias"].any() else "(no clear bias)."),
    )
    cost(src).write_csv(out / "rq2_cost.csv")


if __name__ == "__main__":
    main()
