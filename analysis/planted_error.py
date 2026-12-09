"""M4 acceptance: the planted-error check catches every flipped stylized fact.

uv run python analysis/planted_error.py --seeds 0 1 2 --mode flipped
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from gye_abm.config import load_config
from gye_abm.truth.planted import planted_error_check


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--mode", choices=["flipped", "off"], default="flipped")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("-o", "--set", action="append", default=[], dest="overrides")
    ap.add_argument("--out", type=Path, default=Path("runs/planted_error"))
    args = ap.parse_args()

    rows, checks = [], []
    ok = True
    for seed in args.seeds:
        cfg = load_config(overrides=[*args.overrides, f"seed={seed}"])
        res = planted_error_check(cfg, mode=args.mode, reps=args.reps)
        ok &= res["all_caught"] and res["baseline_all_pass"]
        rows.append(
            {
                "seed": seed,
                "planted": "(none)",
                "caught": None,
                "reversed": None,
                "false_alarms": "",
                "baseline_all_pass": res["baseline_all_pass"],
            }
        )
        for p in res["planted"]:
            rows.append(
                {
                    "seed": seed,
                    "planted": p.fact,
                    "caught": p.caught,
                    "reversed": p.reversed,
                    "false_alarms": ",".join(p.false_alarms),
                    "baseline_all_pass": res["baseline_all_pass"],
                }
            )
            checks.append(
                p.suite.to_frame().with_columns(
                    pl.lit(seed).alias("seed"), pl.lit(p.fact).alias("planted")
                )
            )
        checks.append(
            res["baseline"]
            .to_frame()
            .with_columns(pl.lit(seed).alias("seed"), pl.lit("(none)").alias("planted"))
        )
    table = pl.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    table.write_csv(args.out / f"planted_{args.mode}.csv")
    pl.concat(checks).write_csv(args.out / f"planted_{args.mode}_checks.csv")
    with pl.Config(tbl_rows=100, tbl_width_chars=200):
        print(table)
    print(
        "ALL PLANTED ERRORS CAUGHT" if ok else "VALIDATION LACKS POWER: some planted errors missed"
    )


if __name__ == "__main__":
    main()
