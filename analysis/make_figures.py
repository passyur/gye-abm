"""Rebuild every analysis figure and table from raw run outputs, with one command.

    make figures          # = uv run python analysis/make_figures.py

Nothing is simulated here. The raw outputs are the per-cell files under ``runs/grids/*/cells``
and ``runs/scorecard/cells``, and the probe answers in ``runs/quality``; ``make experiments``
makes them. Stacked tables are rebuilt too, so nothing stale can slip in. Output:
``analysis/figures/m8/*.png`` and the ``*.csv`` each figure was drawn from, plus
``checksums.json`` (same raw outputs and packages, same bytes).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
from pathlib import Path

from gye_abm.grid import collect, load_grid

GRIDS = ("main", "quality", "sensitivity")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("analysis/figures/m8"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("figures")

    need = [args.runs / "grids" / g / "cells" for g in GRIDS]
    need += [
        args.runs / "scorecard" / "cells",
        args.runs / "quality" / "persona_check__llm.parquet",
    ]
    missing = [str(p) for p in need if not p.exists()]
    if missing:
        raise SystemExit(f"missing raw outputs: {', '.join(missing)}. Run `make experiments`.")

    for g in GRIDS:
        collect(load_grid(f"configs/grids/{g}.yaml"), (args.runs / "grids").resolve())
    subprocess.run(
        [sys.executable, "analysis/scorecard.py", "--report-only", "--log-level", "WARNING",
         "--out", str(args.runs / "scorecard")],
        check=True,
        stdout=subprocess.DEVNULL,
    )  # fmt: skip

    from analysis import rq1_realism, rq2_quality, rq3_policy

    if args.out.exists():
        for p in [*args.out.glob("*.png"), *args.out.glob("*.csv")]:
            p.unlink()
    rq1_realism.main(args.runs / "scorecard", args.out)
    rq2_quality.main(args.runs / "grids" / "quality", args.runs / "quality", args.out)
    rq3_policy.main(args.runs / "grids" / "main", args.runs / "grids" / "sensitivity", args.out)

    sums = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted([*args.out.glob("*.png"), *args.out.glob("*.csv")])
    }
    (args.out / "checksums.json").write_text(json.dumps(sums, indent=2) + "\n")
    log.info("%d files in %s", len(sums), args.out)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
