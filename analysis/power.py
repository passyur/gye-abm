"""Pilot power run: how many seeds does the main grid need, and what does a run cost?

    uv run gye-grid configs/grids/pilot.yaml
    uv run python analysis/power.py

**Blind on purpose.** Prints and saves how *noisy* each policy comparison is, never
which way it went or which policy did better, so the analysis plan and the seed
count are fixed without having seen a ranking.

Writes ``runs/grids/pilot/power.csv`` (spread of every policy-vs-policy contrast, with
policy names replaced by a count) and ``cost.csv`` (cost per 1,000 decisions).
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import t as t_dist

from gye_abm.metrics.ranking import PRIMARY, cube


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--grid", type=Path, default=Path("runs/grids/pilot"))
    ap.add_argument("--metric", default=PRIMARY)
    ap.add_argument("--seeds", type=int, nargs="+", default=[10, 20, 30, 40, 60, 80])
    args = ap.parse_args()
    c = cube(pl.read_parquet(args.grid / "outcomes.parquet"), args.metric)
    S = len(c.seeds)

    # per-seed contribution to each effect, around fixed baseline denominators
    m = c.cost
    base = m[:, :1].mean(axis=-1, keepdims=True)
    per_seed = (100.0 * (m[:, 1:] - m[:, :1]) / np.abs(base)).mean(axis=2)  # (b, p, s)
    rows = []
    for i, b in enumerate(c.backends):
        vs_base = per_seed[i].std(axis=-1, ddof=1)
        pair = np.array(
            [
                (per_seed[i, p] - per_seed[i, q]).std(ddof=1)
                for p, q in combinations(range(len(c.policies)), 2)
            ]
        )
        row = {
            "backend": b,
            "pilot_seeds": S,
            "median_sd_vs_baseline": float(np.median(vs_base)),
            "median_sd_pair": float(np.median(pair)),
            "max_sd_pair": float(pair.max()),
        }
        for n in args.seeds:
            k = float(t_dist.ppf(0.975, n - 1)) / np.sqrt(n)
            row[f"halfwidth_n{n}"] = float(np.median(pair)) * k
        rows.append(row)
    power = pl.DataFrame(rows)
    power.write_csv(args.grid / "power.csv")

    runs = pl.read_parquet(args.grid / "runs.parquet")
    cost = (
        runs.group_by("backend", maintain_order=True)
        .agg(
            pl.col("wall_seconds").mean().alias("seconds_per_run"),
            pl.col("decisions").mean().alias("decisions_per_run"),
            (1000 * pl.col("decide_seconds").sum() / pl.col("decisions").sum()).alias(
                "decide_seconds_per_1000"
            ),
        )
        .sort("backend")
    )
    cost.write_csv(args.grid / "cost.csv")
    pl.Config.set_tbl_cols(20).set_tbl_width_chars(200).set_tbl_hide_column_data_types(True)
    print(f"{args.metric}: spread of effects across seeds, in % of baseline")
    print(power)
    print(cost)


if __name__ == "__main__":
    main()
