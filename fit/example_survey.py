"""Write a made-up survey folder in the exact layout a real one needs (docs/survey.md).

    uv run python fit/example_survey.py surveys/example

The answers come from the synthetic truth, NOT from people. Use it to see the format and
to try the fitting and scoring commands before real data exists.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from gye_abm.config import load_config
from gye_abm.truth.extras import add_made_up_extras
from gye_abm.truth.model import generate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--respondents", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        ap.error(f"{args.out} already has files in it; choose a new folder")
    cfg = load_config(
        overrides=[
            f"seed={args.seed}",
            f"truth.n_respondents={args.respondents}",
            "truth.premium_question=true",
        ]
    )
    _, data = generate(cfg)
    # made-up weights, only to show the column
    w = np.random.default_rng(args.seed).uniform(0.5, 2.0, data.respondents.height).round(2)
    data.tables["respondents"] = data.respondents.with_columns(pl.Series("weight", w))
    add_made_up_extras(data, cfg, seed=args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, df in data.tables.items():
        df.write_csv(args.out / f"{name}.csv")
    print(f"wrote {args.out}: {args.respondents} MADE-UP respondents")


if __name__ == "__main__":
    main()
