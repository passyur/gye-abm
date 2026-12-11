# %% [markdown]
# # Money or mandates? What the reversals in the rerun have in common
#
# **Exploratory**: the question came from seeing the rerun's results, so it is not one of plan2.md's
# tests. `make figures-rerun` runs it. **SYNTHETIC GROUND TRUTH.**

# %%
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from gye_abm.metrics.ranking import cube

PAIR = ["rules", "behavioral_mnl"]
MONEY = ("insurance_discount", "subsidy", "subsidy_landlords")
MANDATES = ("code", "landlord_requirement")
WORLD = ["template", "weather", "backend", "seed"]


def across_settings(sweep: pl.DataFrame) -> pl.DataFrame:
    """For each money/mandate pair: in how many placeholder settings does each backend prefer which?

    Counts point estimates, without intervals."""
    cubes = [
        cube(sweep.filter(pl.col("variant") == v), backends=PAIR)
        for v in sorted(sweep["variant"].unique())
    ]
    pol = cubes[0].policies
    E = np.stack([c.effects() for c in cubes])  # setting, backend, policy
    rows = []
    for m in MONEY:
        for k in MANDATES:
            d = E[:, :, pol.index(m)] - E[:, :, pol.index(k)]  # below zero: money is better
            money, mandate = d[:, 0] < 0, d[:, 1] > 0
            both = int((money & mandate).sum())
            rows.append((m, k, int(money.sum()), int(mandate.sum()), both, len(d)))
    cols = ["money", "mandate", "rules_prefers_money", "behavioral_prefers_mandate", "both"]
    return pl.DataFrame(rows, schema=[*cols, "settings"], orient="row")


def mitigation(main: pl.DataFrame) -> pl.DataFrame:
    """Change in the share of homes with defensible space (mean over the run), in points."""
    col = "ds_share_mean"
    base = main.filter(pl.col("policy") == "baseline").select(*WORLD, pl.col(col).alias("base"))
    return (
        main.filter(pl.col("policy").is_in([*MONEY, *MANDATES]))
        .join(base, on=WORLD, validate="m:1")
        .group_by("policy", "backend")
        .agg((100 * (pl.col(col) - pl.col("base"))).mean().alias("ds_points"))
        .sort("backend", "policy")
    )


def main(main_grid: Path, sweep: Path, out: Path) -> None:
    across_settings(pl.read_parquet(sweep / "outcomes.parquet")).write_csv(
        out / "rq3_money_vs_mandates.csv"
    )
    mitigation(pl.read_parquet(main_grid / "outcomes.parquet")).write_csv(
        out / "rq3_mitigation_by_policy.csv", float_precision=2
    )
