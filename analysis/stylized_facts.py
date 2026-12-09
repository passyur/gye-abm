"""Which stylized facts does each backend reproduce on the held-out respondents?

    uv run python analysis/stylized_facts.py --backends rules random

SYNTHETIC GROUND TRUTH: this tests the pipeline and whether a backend recovers
known patterns. It cannot show that any backend is realistic.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from gye_abm.backends import make_backend
from gye_abm.config import STYLIZED_FACTS, load_config
from gye_abm.truth.bridge import answer_with_backend
from gye_abm.truth.data import make_design, split_ids
from gye_abm.truth.facts import run_suite
from gye_abm.truth.model import TruthModel

CAVEAT = (
    "Synthetic ground truth: a pipeline and recovery test, not evidence that any "
    "backend is realistic."
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", nargs="+", default=["rules", "random"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("-o", "--set", action="append", default=[], dest="overrides")
    ap.add_argument("--out", type=Path, default=Path("runs/stylized_facts"))
    args = ap.parse_args()

    cfg = load_config(overrides=[*args.overrides, f"seed={args.seed}"])
    design = make_design(cfg)
    _, test_ids = split_ids([r.id for r in design.respondents], cfg.truth.test_share, cfg.seed)
    test = design.subset(test_ids)
    frames = []
    truth = TruthModel(cfg).respond(test)
    truth.validate().raise_if_failed()
    frames.append(
        run_suite(truth.tables, cfg).to_frame().with_columns(pl.lit("truth").alias("source"))
    )
    for name in args.backends:
        be_cfg = load_config(
            overrides=[*args.overrides, f"seed={args.seed}", f"backend.name={name}"]
        )
        data = answer_with_backend(make_backend(be_cfg), test, be_cfg)
        data.validate().raise_if_failed()
        frames.append(
            run_suite(data.tables, be_cfg).to_frame().with_columns(pl.lit(name).alias("source"))
        )
    table = pl.concat(frames)
    args.out.mkdir(parents=True, exist_ok=True)
    table.write_csv(args.out / f"facts_seed{args.seed}.csv")
    order = {f: i for i, f in enumerate(STYLIZED_FACTS)}
    wide = (
        table.select("source", "fact", "fact_status")
        .unique(maintain_order=True)
        .pivot(on="source", index="fact", values="fact_status")
        .sort(pl.col("fact").replace_strict(order))
        .select("fact", "truth", *args.backends)
    )
    with pl.Config(tbl_rows=50, tbl_width_chars=200):
        print(wide)
    print(CAVEAT)


if __name__ == "__main__":
    main()
