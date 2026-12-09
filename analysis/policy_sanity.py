"""M3 acceptance: every policy moves outcomes in its expected direction.

uv run python analysis/policy_sanity.py --seeds 8 --backend rules
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from gye_abm.metrics.sanity import run_sanity


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--backend", default="rules")
    ap.add_argument("-o", "--set", action="append", default=[], dest="overrides")
    ap.add_argument("--out", type=Path, default=Path("runs/policy_sanity"))
    args = ap.parse_args()

    res = run_sanity(list(range(args.seeds)), backend=args.backend, extra_overrides=args.overrides)
    table = pl.DataFrame(res["rows"])
    args.out.mkdir(parents=True, exist_ok=True)
    table.write_csv(args.out / f"sanity_{args.backend}.csv")
    (args.out / f"summaries_{args.backend}.json").write_text(
        json.dumps({f"{p}|{s}": v for (p, s), v in res["summaries"].items()}, default=str, indent=1)
    )
    with pl.Config(tbl_rows=50, tbl_width_chars=200, float_precision=4):
        print(table.drop("note"))
    print(
        "ALL PASS" if res["all_pass"] else "SOME EXPECTATIONS FAILED: investigate before reporting"
    )


if __name__ == "__main__":
    main()
