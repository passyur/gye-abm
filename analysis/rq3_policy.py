# %% [markdown]
# # RQ3: do policies rank the same whichever backend drives the agents?
#
# The headline question. Hypotheses, the primary outcome and the decision rules were fixed
# in `analysis/plan.md` before the full grid ran.
#
#     uv run python analysis/rq3_policy.py
#
# Reads `runs/grids/main` and `runs/grids/sensitivity`. The rerun after the insurance gap was
# closed (`analysis/plan2.md`; grids `main2`, `sensitivity2`, `rl_seeds`) uses the same code:
# `make figures-rerun`.

# %%
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis._style import (
    BLUE,
    DIV,
    GRAY,
    INK,
    MUTED,
    ORANGE,
    SEQ,
    clean,
    finish,
    name,
    setup,
)
from gye_abm.metrics.ranking import (
    PRIMARY,
    EffectCube,
    ci,
    cube,
    effect_table,
    reversals,
    tau,
    tau_table,
)
from gye_abm.metrics.sanity import EXPECTATIONS

PAIR = ("rules", "behavioral_mnl")  # the confirmatory comparison
ORDER = ["rules", "behavioral_mnl", "behavioral_gbt", "rl_human", "rl", "random"]
SECONDARY = {
    "structures_destroyed_per_year": "Homes lost",
    "persons_harmed": "People harmed",
    "reward_loss_per_household_year": "Households' own cost",
}
UNMODELLED = "insurance_discount"  # no premium question in the synthetic survey
COMPONENTS = ["structure", "harm", "mitigation", "evacuation", "move"]


@dataclass(frozen=True)
class Round:
    """What differs between the first run of this analysis (M8) and the rerun."""

    effects_note: str
    pairs_note: str
    sensitivity_seeds: int


M8 = Round(
    effects_note="Plain RL never trained with a policy.",
    pairs_note="\nAll three reversals involve the insurance discount, which the "
    "behavioral model cannot respond to: its survey never asks about premiums.",
    sensitivity_seeds=8,
)
RERUN = Round(
    effects_note="Both RL backends trained in one of the nine.",
    pairs_note="",
    sensitivity_seeds=16,
)


def load(src: Path) -> pl.DataFrame:
    df = pl.read_parquet(src / "outcomes.parquet")
    # a cost, like the others: lower is better
    return df.with_columns(
        (-pl.col("reward_per_household_year")).alias("reward_loss_per_household_year")
    )


# %% Effects and ranks
def fig_effects(t: pl.DataFrame, path: Path, rnd: Round = M8) -> None:
    d = t.filter(pl.col("metric") == PRIMARY)
    order = (
        d.filter(pl.col("backend").is_in(list(PAIR)))
        .group_by("policy", maintain_order=True)
        .agg(pl.col("effect_pct").mean())
        .sort("effect_pct", descending=True)["policy"]
        .to_list()
    )
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.2), sharex=True, sharey=True)
    y = np.arange(len(order))
    for ax, b in zip(axes.flat, ORDER, strict=True):
        e = d.filter(pl.col("backend") == b)
        e = e.sort(pl.col("policy").replace_strict({p: i for i, p in enumerate(order)}))
        v = e["effect_pct"].to_numpy()
        lo, hi = e["ci_lo"].to_numpy(), e["ci_hi"].to_numpy()
        clear = (lo > 0) | (hi < 0)
        for on, c in ((True, BLUE), (False, GRAY)):
            k = clear == on
            ax.errorbar(v[k], y[k], xerr=[v[k] - lo[k], hi[k] - v[k]], fmt="o", ms=5.5, lw=1.5,
                        color=c)  # fmt: skip
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_title(name(b))
        clean(ax)
    axes[0, 0].set_yticks(y, [name(p) for p in order])
    fig.supxlabel("Change in social cost against no policy, %", fontsize=8, color=MUTED, y=0.085)
    finish(
        fig,
        path,
        "What each policy does, by who drives the agents",
        "Left of zero is better. Blue: the 95% interval excludes zero; gray: it does not. Mean of "
        "nine worlds, equal weight.\nAlert and warning programs are free here (their cost is still "
        f"a placeholder of $0). {rnd.effects_note}",
    )


def fig_ranks(t: pl.DataFrame, taus: pl.DataFrame, path: Path) -> None:
    d = t.filter(pl.col("metric") == PRIMARY)
    pols = d.filter(pl.col("backend") == PAIR[0]).sort("rank")["policy"].to_list()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.5), width_ratios=[1, 1])
    R = np.array(
        [
            [d.filter((pl.col("policy") == p) & (pl.col("backend") == k))["rank"][0] for k in ORDER]
            for p in pols
        ]
    )
    a.imshow(len(pols) + 1 - R, cmap=SEQ, aspect="auto")
    for (i, j), v in np.ndenumerate(R):
        a.text(j, i, str(v), ha="center", va="center", color="white" if v <= 3 else INK)
    a.set_yticks(range(len(pols)), [name(p) for p in pols])
    a.set_title("Rank by social cost (1 = best)")

    T = np.full((len(ORDER), len(ORDER)), np.nan)
    rel = {}
    for r in taus.filter(pl.col("metric") == PRIMARY).iter_rows(named=True):
        i, j = ORDER.index(r["a"]), ORDER.index(r["b"])
        T[max(i, j), min(i, j)] = r["tau"]
        rel[r["a"]], rel[r["b"]] = r["reliability_a"], r["reliability_b"]
    b.imshow(np.ma.masked_invalid(T), cmap=DIV, vmin=-1, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(T):
        if not np.isnan(v):
            b.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.7 else INK)
        elif i == j:
            b.text(j, i, f"({rel[ORDER[i]]:.2f})", ha="center", va="center", color=MUTED)
    b.set_yticks(range(len(ORDER)), [name(k) for k in ORDER])
    b.set_title("Agreement (Kendall's tau)")
    for ax in (a, b):
        ax.set_xticks(range(len(ORDER)), [name(k) for k in ORDER], rotation=35, ha="right",
                      fontsize=7)  # fmt: skip
        clean(ax, grid=None)
    finish(
        fig,
        path,
        "Do the policy rankings agree?",
        "Tau: 1 = same order, 0 = unrelated, -1 = reversed. In brackets: how well a backend's "
        "ranking agrees with itself\nbetween two halves of its seeds, a rough "
        "ceiling for any pair.",
    )


# %% Reversals in the confirmatory pair
def fig_reversals(rev: pl.DataFrame, path: Path, rnd: Round = M8) -> None:
    d = rev.filter(
        (pl.col("metric") == PRIMARY) & (pl.col("a") == PAIR[0]) & (pl.col("b") == PAIR[1])
    )
    d = d.sort("status", "diff_a")
    y = np.arange(d.height)[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 5.2), sharex=True, sharey=True)
    col = [ORANGE if s == "confirmed" else BLUE if s == "agree" else GRAY for s in d["status"]]
    for ax, k, b in zip(axes, ("a", "b"), PAIR, strict=True):
        v, lo, hi = (d[c].to_numpy() for c in (f"diff_{k}", f"{k}_lo", f"{k}_hi"))
        for i in range(d.height):
            ax.errorbar(v[i], y[i], xerr=[[v[i] - lo[i]], [hi[i] - v[i]]], fmt="o", ms=5, lw=1.5,
                        color=col[i])  # fmt: skip
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_title(name(b))
        ax.set_xlabel("First minus second, points of social cost")
        clean(ax)
    axes[0].set_yticks(
        y,
        [f"{name(p)} vs {name(q)}" for p, q in d.select("policy_1", "policy_2").iter_rows()],
        fontsize=6.8,
    )
    for c, lab in ((ORANGE, "Reversed"), (BLUE, "Same order"), (GRAY, "Not settled")):
        axes[0].plot([], [], "o", color=c, label=lab)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(
        h, lab, loc="upper left", bbox_to_anchor=(0.01, 1 - 0.27 / 5.2), ncol=3, frameon=False
    )
    finish(
        fig,
        path,
        "Which policy wins, pair by pair",
        "Left of zero: the first policy is better. Reversed or same order only when both 95% "
        "intervals exclude zero." + rnd.pairs_note,
        head=0.55,
    )


# %% Sensitivity to the placeholders
def sensitivity(src: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    df = load(src)
    pts = pl.read_parquet(src / "variants.parquet")
    rows = []
    for v in pts["variant"]:
        c = cube(df.filter(pl.col("variant") == v), backends=list(PAIR))
        e = c.effects()
        boot = c.boot(500)
        lo, hi = ci(np.array([tau(x[0], x[1]) for x in boot]))
        rev = reversals(c, boot)
        rows.append(
            {
                "variant": v,
                "tau": tau(e[0], e[1]),
                "tau_lo": lo,
                "tau_hi": hi,
                "best_rules": c.policies[int(e[0].argmin())],
                "best_behavioral": c.policies[int(e[1].argmin())],
                "reversals": int((rev["status"] == "confirmed").sum()),
            }
        )
    t = pl.DataFrame(rows).join(pts, on="variant")
    params = [c for c in pts.columns if c != "variant"]
    drivers = []
    for p in params:
        r = spearmanr(t[p].to_numpy(), t["tau"].to_numpy())
        drivers.append({"parameter": p, "spearman": float(r.statistic), "p": float(r.pvalue)})
    return t, pl.DataFrame(drivers).sort(pl.col("spearman").abs(), descending=True)


PARAMS = {
    "fire_spread": "Fire spread",
    "ember_p": "Ember spotting",
    "ds_factor_basic": "Spread into cleared homes",
    "harm_per_person": "Value placed on harm",
    "truth_mitigation": "True mitigation effects",
    "truth_evacuation": "True evacuation effects",
    "truth_delay_log_min": "True waiting time",
}


def fig_sensitivity(t: pl.DataFrame, drivers: pl.DataFrame, path: Path, rnd: Round = M8) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.3), width_ratios=[1.15, 1])
    s = t.sort("tau")
    x = np.arange(s.height)
    v = s["tau"].to_numpy()
    a.errorbar(x, v, yerr=[v - s["tau_lo"].to_numpy(), s["tau_hi"].to_numpy() - v], fmt="o", ms=5,
               lw=1, color=BLUE, ecolor="#b9d3f5")  # fmt: skip
    a.axhline(0, color=MUTED, lw=1)
    a.set_ylim(-1, 1.05)
    a.set_xticks([])
    a.set_xlabel(f"{s.height} settings of the placeholders, sorted")
    a.set_title("Agreement, rules vs behavioral (Kendall's tau)")
    clean(a, "y")
    d = drivers.reverse()
    y = np.arange(d.height)
    b.barh(y, d["spearman"], height=0.55, color=[BLUE if p < 0.05 else GRAY for p in d["p"]])
    b.axvline(0, color=MUTED, lw=1)
    b.set_xlim(-1, 1)
    b.set_yticks(y, [PARAMS.get(p, p) for p in d["parameter"]])
    b.set_title("What agreement depends on (Spearman)")
    clean(b)
    finish(
        fig,
        path,
        "Does the answer survive other placeholder values?",
        f"Three dry worlds, {rnd.sensitivity_seeds} seeds per setting; the behavioral model is "
        "refitted each time. Left: 95% intervals over seeds.\nRight: blue = p < 0.05, before "
        "allowing for testing seven.",
    )


# %% After the fact: the same question without the policy one backend cannot respond to
def without_discount(df: pl.DataFrame, sens: pl.DataFrame) -> pl.DataFrame:
    """EXPLORATORY, added after the results were seen (plan.md, Deviations).

    The synthetic survey never asks about premiums, so the behavioral model has no premium
    term and the insurance discount cannot change its mitigation. Reversals that involve the
    discount say the survey has a gap, not that people were modelled as behaving otherwise."""
    rows = []
    for label, drop in (("as registered, 7 policies", []), ("without it, 6", [UNMODELLED])):
        c = cube(df.filter(~pl.col("policy").is_in(drop)), backends=list(PAIR))
        e, boot = c.effects(), c.boot()
        lo, hi = ci(np.array([tau(x[0], x[1]) for x in boot]))
        n = dict(reversals(c, boot)["status"].value_counts().iter_rows())
        v = []
        for _, g in sens.filter(~pl.col("policy").is_in(drop)).group_by(
            "variant", maintain_order=True
        ):
            x = cube(g, backends=list(PAIR)).effects()
            v.append(tau(x[0], x[1]))
        rows.append(
            {
                "policies": label,
                "tau": tau(e[0], e[1]),
                "ci_lo": lo,
                "ci_hi": hi,
                "reversed": n.get("confirmed", 0),
                "same_order": n.get("agree", 0),
                "not_settled": n.get("unresolved", 0),
                "sensitivity_share_tau_positive": float(np.mean(np.array(v) > 0)),
                "sensitivity_median_tau": float(np.median(v)),
            }
        )
    return pl.DataFrame(rows)


# %% Rerun only (plan2.md): did the two problems found in M8 go away?
TOURIST_DELAY = "evac_delay_min_tourist"
SAME_DELAY_MIN = 0.1  # plan2.md: a change inside this counts as none
M8_REVERSALS = ("subsidy_landlords", "code", "landlord_requirement")  # each vs the discount


def rerun_checks(c: EffectCube, boot: np.ndarray, rl_seeds: pl.DataFrame) -> pl.DataFrame:
    """H4 and H5 of plan2.md, with the plan's own decision rules."""
    r = reversals(c, boot).filter((pl.col("a") == PAIR[0]) & (pl.col("b") == PAIR[1]))
    rows = []
    for p in M8_REVERSALS:
        x = r.filter(
            pl.col("policy_1").is_in([p, UNMODELLED]) & pl.col("policy_2").is_in([p, UNMODELLED])
        ).row(0, named=True)
        flip = 1.0 if x["policy_1"] == UNMODELLED else -1.0
        for k, b in zip(("a", "b"), PAIR, strict=True):
            lo, hi = sorted((flip * x[f"{k}_lo"], flip * x[f"{k}_hi"]))
            rows.append(
                {
                    "hypothesis": "H4 the M8 reversals came from the survey gap",
                    "quantity": f"discount minus {p}, {b}, points",
                    "value": flip * x[f"diff_{k}"],
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "status": x["status"],
                }
            )
    h4 = all(x["status"] != "confirmed" for x in rows)
    rows = [{**x, "supported": h4} for x in rows]

    humans = [b for b in rl_seeds["backend"].unique(maintain_order=True) if "human" in b]
    on = ["backend", "seed"]
    keep = [*on, TOURIST_DELAY, "persons_harmed", PRIMARY]
    base = rl_seeds.filter(pl.col("policy") == "baseline").select(keep)
    code = rl_seeds.filter(pl.col("policy") == "code").select(keep)
    d = code.join(base, on=on, suffix="_base", validate="1:1")
    checks = []
    for metric, label in (
        (TOURIST_DELAY, "tourists' evacuation delay, minutes"),
        ("persons_harmed", "people harmed per run"),
        (PRIMARY, "social cost, $ per household-year"),
    ):
        for k in humans:
            x = d.filter(pl.col("backend") == k).sort("seed")
            m = (x[metric] - x[f"{metric}_base"]).drop_nulls().to_numpy()
            g = np.random.default_rng(0)
            lo, hi = ci(m[g.integers(0, len(m), (2000, len(m)))].mean(axis=1))
            ok = lo > -SAME_DELAY_MIN and hi < SAME_DELAY_MIN
            checks.append(
                {
                    "hypothesis": "H5 a code does not reach tourists under human-like RL",
                    "quantity": f"change in {label}, {k}",
                    "value": float(m.mean()),
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "status": ("within" if ok else "NOT within") + f" {SAME_DELAY_MIN} min"
                    if metric == TOURIST_DELAY
                    else "reported only",
                }
            )
    h5 = all(not x["status"].startswith("NOT") for x in checks)
    return pl.DataFrame(rows + [{**x, "supported": h5} for x in checks])


# %% The plan's hypotheses, and wrong-direction flags
def hypotheses(c: EffectCube, boot: np.ndarray, taus: pl.DataFrame) -> pl.DataFrame:
    """One row per pre-registered test, with the plan's own decision rule applied."""
    i, j = c.backends.index(PAIR[0]), c.backends.index(PAIR[1])
    e = c.effects()
    k = taus.filter(
        (pl.col("metric") == PRIMARY) & (pl.col("a") == PAIR[0]) & (pl.col("b") == PAIR[1])
    ).row(0, named=True)
    rows = [
        {
            "hypothesis": "H1 rankings agree better than chance",
            "quantity": "Kendall's tau",
            "value": k["tau"],
            "ci_lo": k["ci_lo"],
            "ci_hi": k["ci_hi"],
            "supported": k["tau"] > 0 and k["ci_lo"] > 0,
        }
    ]
    for level in (0.95, 0.99):
        r = reversals(c, boot, level).filter((pl.col("a") == PAIR[0]) & (pl.col("b") == PAIR[1]))
        n = r["status"].value_counts().rows_by_key("status", named=True, unique=True)
        rows.append(
            {
                "hypothesis": "H2 rankings are not the same",
                "quantity": f"confirmed reversals of {r.height} pairs, {level:.0%} intervals"
                f" (same order: {n.get('agree', {}).get('count', 0)})",
                "value": float(n.get("confirmed", {}).get("count", 0)),
                "ci_lo": None,
                "ci_hi": None,
                "supported": "confirmed" in n,
            }
        )
    each = []
    for p in ("early_warning", "tourist_alerts"):
        q = c.policies.index(p)
        lo, hi = ci(boot[:, i, q] - boot[:, j, q])
        each.append(hi < 0)
        rows.append(
            {
                "hypothesis": "H3 evacuation policies do better under rules",
                "quantity": f"{p}: effect under rules minus behavioral, points",
                "value": float(e[i, q] - e[j, q]),
                "ci_lo": lo,
                "ci_hi": hi,
                "supported": hi < 0,
            }
        )
    rows[-1]["supported"] = rows[-2]["supported"] = all(each)  # both are needed
    return pl.DataFrame(rows)


def directions(df: pl.DataFrame) -> pl.DataFrame:
    """Does each policy move its own target the expected way, under every backend?"""
    rows = []
    for b in ORDER:
        d = df.filter(pl.col("backend") == b)
        runs = {
            (r["policy"], r["template"], r["weather"], r["seed"]): r
            for r in d.iter_rows(named=True)
        }
        for x in EXPECTATIONS:
            per_seed: dict[int, list[float]] = {}
            for (p, t, w, s), r in runs.items():
                if p != x.policy:
                    continue
                v, v0 = x.fn(r), x.fn(runs[("baseline", t, w, s)])
                if v is not None and v0 is not None:
                    per_seed.setdefault(s, []).append(v - v0)
            m = np.array([np.mean(v) for v in per_seed.values()])
            g = np.random.default_rng(0)
            lo, hi = ci(m[g.integers(0, len(m), (2000, len(m)))].mean(axis=1))
            wrong = hi < 0 if x.direction > 0 else lo > 0
            right = lo > 0 if x.direction > 0 else hi < 0
            # the insured-owner share also moves when only *who stays insured* changes
            same = x.metric == "ds_share_mean_insured_owner" and all(
                r["ds_share_mean"] == runs[("baseline", t, w, s)]["ds_share_mean"]
                for (p, t, w, s), r in runs.items()
                if p == x.policy
            )
            rows.append(
                {
                    "backend": b,
                    "policy": x.policy,
                    "target": x.metric,
                    "expected": "up" if x.direction > 0 else "down",
                    "change": float(m.mean()),
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "flag": "mitigation unchanged"
                    if same
                    else "WRONG WAY"
                    if wrong
                    else "ok"
                    if right
                    else "no clear change",
                }
            )
    return pl.DataFrame(rows)


# %%
def by_world(c: EffectCube) -> pl.DataFrame:
    i, j = c.backends.index(PAIR[0]), c.backends.index(PAIR[1])
    rows = []
    for w, world in enumerate(c.worlds):
        e = c.effects(worlds=np.array([w]))
        b = np.array([tau(x[i], x[j]) for x in c.boot(1000, worlds=np.array([w]))])
        lo, hi = ci(b)
        rows.append(
            {
                "world": world,
                "tau": tau(e[i], e[j]),
                "ci_lo": lo,
                "ci_hi": hi,
                "best_rules": c.policies[int(e[i].argmin())],
                "best_behavioral": c.policies[int(e[j].argmin())],
            }
        )
    return pl.DataFrame(rows)


def components(df: pl.DataFrame) -> pl.DataFrame:
    """Change in each part of social cost, $ per household-year (mean over worlds)."""
    cols = [(pl.col(f"social_{k}") / pl.col("household_years")).alias(k) for k in COMPONENTS]
    m = (
        df.with_columns(*cols)
        .group_by("backend", "policy", "template", "weather", maintain_order=True)
        .agg(pl.col(COMPONENTS).mean())
        .group_by("backend", "policy", maintain_order=True)
        .agg(pl.col(COMPONENTS).mean())
    )
    base = m.filter(pl.col("policy") == "baseline").drop("policy")
    return (
        m.filter(pl.col("policy") != "baseline")
        .join(base, on="backend", suffix="_base")
        .select(
            "backend", "policy", *[(pl.col(k) - pl.col(f"{k}_base")).alias(k) for k in COMPONENTS]
        )
        .with_columns(pl.sum_horizontal(COMPONENTS).alias("total"))
        # what the program could cost per household-year before it stops paying for itself
        .with_columns((-pl.col("total")).clip(0.0).alias("break_even_program_cost"))
        .sort("backend", "total", "policy")
    )


def main(
    src: Path = Path("runs/grids/main"),
    sens: Path = Path("runs/grids/sensitivity"),
    out: Path = Path("analysis/figures/m8"),
    rl_seeds: Path | None = None,
) -> None:
    """``rl_seeds`` (a grid directory) marks the rerun; without it this is M8."""
    rnd = M8 if rl_seeds is None else RERUN
    setup()
    out.mkdir(parents=True, exist_ok=True)
    df = load(src)
    effects, taus, revs = [], [], []
    for metric in (PRIMARY, *SECONDARY):
        # a per-run count can be zero at baseline in a calm world; average those worlds jointly
        c = cube(df, metric, backends=ORDER)
        if metric != PRIMARY:
            c = EffectCube(c.cost.mean(axis=2, keepdims=True), c.backends, c.policies,
                           ["all worlds"], c.seeds, metric)  # fmt: skip
        boot = c.boot()
        effects.append(effect_table(c, boot))
        taus.append(tau_table(c, boot))
        revs.append(reversals(c, boot))
        if metric == PRIMARY:
            hypotheses(c, boot, taus[-1]).write_csv(out / "rq3_hypotheses.csv")
            if rl_seeds is not None:
                d = load(rl_seeds)
                rerun_checks(c, boot, d).write_csv(out / "rq3_rerun_checks.csv")
                s6 = cube(d)
                effect_table(s6, s6.boot()).write_csv(out / "rq3_rl_seeds.csv")
    t, k, r = pl.concat(effects), pl.concat(taus), pl.concat(revs)
    t.write_csv(out / "rq3_effects.csv")
    k.write_csv(out / "rq3_tau.csv")
    r.write_csv(out / "rq3_pairs.csv")
    directions(df).write_csv(out / "rq3_directions.csv")
    by_world(cube(df, backends=ORDER)).write_csv(out / "rq3_by_world.csv")
    components(df).write_csv(out / "rq3_components.csv")
    if rl_seeds is None:
        without_discount(df, load(sens)).write_csv(out / "rq3_without_discount.csv")
    fig_effects(t, out / "rq3_effects.png", rnd)
    fig_ranks(t, k, out / "rq3_ranks.png")
    fig_reversals(r, out / "rq3_pairs.png", rnd)

    s, drivers = sensitivity(sens)
    s.write_csv(out / "rq3_sensitivity.csv")
    drivers.write_csv(out / "rq3_sensitivity_drivers.csv")
    fig_sensitivity(s, drivers, out / "rq3_sensitivity.png", rnd)


if __name__ == "__main__":
    main()
