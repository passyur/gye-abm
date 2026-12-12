# %% [markdown]
# # The Jackson comparison with run events sized from regional fire history
#
# Plan: `analysis/plan_blowups.md` ("Then"). Same seeds, policies and backends as
# `analysis/jackson.py`; fire from the second calibration plus fitted run events
# (`configs/fire/runs_fitted.yaml`), with q at half and double on Jackson's land. Compared with the
# current fire and both calibrations.
#
#     make fit-runs blowups
#
# **SYNTHETIC GROUND TRUTH.** How people decide is synthetic; ordinary spread is fitted to real
# fires, and run frequency and size to the region's fire record.

# %%
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analysis.jackson as J
import analysis.run_sweep as RS
from analysis._style import GRAY, INK, MUTED, clean, finish, name, setup

PAIR = J.PAIR
ROOT = Path(__file__).resolve().parents[1]
HUES = RS.HUES
TICKS = ["current", "first\ncalibration", "second\ncalibration", "runs\nq/2", "runs\nq", "runs\n2q"]


def q_fitted() -> float:
    doc = yaml.safe_load((ROOT / "configs/fire/runs_fitted.yaml").read_text())
    p = doc["event"]["run_probability"]
    return float(np.mean([p["dry"], p["extreme"]]))  # the grids use both presets equally


def lands(q: float) -> dict[str, tuple[dict[str, str], dict[str, float], str]]:
    """land -> (grid -> label, grid -> q for the run grids, the current-fire grid)."""
    j = {
        "jackson": "current fire",
        "jackson_cal": "first calibration",
        "jackson_cal2": "second calibration (q = 0)",
        "jackson_fitruns_half": f"fitted runs, q/2 = {q / 2:.4f}",
        "jackson_fitruns": f"fitted runs, q = {q:.4f}",
        "jackson_fitruns_double": f"fitted runs, 2q = {2 * q:.4f}",
    }
    m = {
        "jackson_madeup": "current fire",
        "jackson_madeup_cal": "first calibration",
        "jackson_madeup_cal2": "second calibration (q = 0)",
        "jackson_madeup_fitruns": f"fitted runs, q = {q:.4f}",
    }
    qj = {
        "jackson_cal2": 0.0,
        "jackson_fitruns_half": q / 2,
        "jackson_fitruns": q,
        "jackson_fitruns_double": 2 * q,
    }
    qm = {"jackson_madeup_cal2": 0.0, "jackson_madeup_fitruns": q}
    return {"Jackson": (j, qj, "jackson"), "made-up land": (m, qm, "jackson_madeup")}


def figure(per: pl.DataFrame, labels: list[str], path: Path) -> None:
    f, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    t0 = per.filter(pl.col("land") == "Jackson")
    pols = [p for p in t0["policy"].unique(maintain_order=True).to_list() if p != "baseline"]
    for ax, be in zip(axes, PAIR, strict=True):
        for j, p in enumerate(pols):
            t = t0.filter((pl.col("backend") == be) & (pl.col("policy") == p))
            t = t.with_columns(
                pl.col("setup").replace_strict(labels, range(len(labels))).alias("x")
            )
            t = t.sort("x")
            x = t["x"].to_numpy() + (j - len(pols) / 2) * 0.04
            ax.errorbar(
                x,
                t["effect_pct"],
                yerr=[t["effect_pct"] - t["ci_lo"], t["ci_hi"] - t["effect_pct"]],
                color=HUES[j],
                lw=1.4,
                marker="o",
                ms=3.5,
                capsize=0,
                label=name(p),
            )
        ax.axhline(0, color=INK, lw=0.8)
        ax.axvline(2.5, color=GRAY, lw=0.8, ls=":")
        ax.set_xticks(range(len(labels)), TICKS, fontsize=7)
        ax.set_title(name(be), loc="left", color=INK)
        ax.set_xlabel("Fire settings", color=MUTED)
        clean(ax, "y")
    axes[0].set_ylabel("Change in social cost against no policy, %")
    axes[1].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    finish(
        f,
        path,
        "Policy effects with run events sized from the region's fire record, Jackson",
        "Teton County's people on Jackson's land, 1,200 homes, ten years, one fire a season, "
        "dry and extreme weather, 32 seeds, 95% intervals.\nq: chance a fire event is a run "
        "(FIRED and FPA-FOD, 2001-2014); run spread fitted to FIRED's run days. Synthetic "
        "ground truth for how people decide\n(analysis/plan_blowups.md).",
        head=0.25,
    )


def main(src: Path, out: Path) -> None:
    setup()
    out.mkdir(parents=True, exist_ok=True)
    q = q_fitted()
    pers, answers, sizes = [], [], []
    for land, (setups, qs, current) in lands(q).items():
        outcomes = {k: pl.read_parquet(src / k / "outcomes.parquet") for k in setups}
        RS.SETUPS, RS.Q, RS.CURRENT = setups, qs, current
        J.SETUPS = setups
        base = J.baselines(outcomes)
        per, ans = RS.analyse(outcomes)
        lit = pl.lit(land).alias("land")
        pers.append(per.with_columns(lit))
        answers.append(pl.concat([base, ans]).with_columns(lit))
        sizes.append(RS.runs(outcomes).with_columns(lit))
    per, ans, size = pl.concat(pers), pl.concat(answers), pl.concat(sizes)
    per.write_csv(out / "effects.csv", float_precision=4)
    ans.write_csv(out / "answers.csv", float_precision=4)
    size.write_csv(out / "fire_size.csv", float_precision=3)
    figure(per, list(lands(q)["Jackson"][0].values()), out / "blowups.png")
    with pl.Config(tbl_rows=300, fmt_str_lengths=60, tbl_width_chars=190, float_precision=3):
        print(ans)
        print(size)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("runs/grids"))
    ap.add_argument("--out", type=Path, default=Path("analysis/figures/blowups"))
    a = ap.parse_args()
    main(a.src, a.out)
