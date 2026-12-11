"""Rebuild every analysis figure and table from raw run outputs, with one command.

    make figures          # = uv run python analysis/make_figures.py            (M8)
    make figures-rerun    # = uv run python analysis/make_figures.py --rerun    (plan2.md)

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
RERUN_GRIDS = ("main2", "sensitivity2", "rl_seeds")  # RQ3 only, analysis/plan2.md


def rerun(runs: Path, out: Path) -> None:
    """RQ3 again after the insurance gap was closed."""
    grids = runs / "grids"
    missing = [g for g in RERUN_GRIDS if not (grids / g / "cells").exists()]
    if missing:
        raise SystemExit(f"missing grids: {', '.join(missing)}. Run `make experiments-rerun`.")
    for g in RERUN_GRIDS:
        collect(load_grid(f"configs/grids/{g}.yaml"), grids.resolve())

    from analysis import money_vs_mandates, rq3_policy

    clear(out)
    rq3_policy.main(grids / "main2", grids / "sensitivity2", out, rl_seeds=grids / "rl_seeds")
    money_vs_mandates.main(grids / "main2", grids / "sensitivity2", out)
    checksums(out)


def clear(out: Path) -> None:
    for p in [*out.glob("*.png"), *out.glob("*.csv")]:
        p.unlink()


def checksums(out: Path) -> None:
    sums = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted([*out.glob("*.png"), *out.glob("*.csv")])
    }
    (out / "checksums.json").write_text(json.dumps(sums, indent=2) + "\n")
    logging.getLogger("figures").info("%d files in %s", len(sums), out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--rerun", action="store_true", help="RQ3 rerun (plan2.md) instead of M8")
    args = ap.parse_args()
    args.out = args.out or Path("analysis/figures") / ("rerun" if args.rerun else "m8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.rerun:
        rerun(args.runs, args.out)
        return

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

    clear(args.out)
    rq1_realism.main(args.runs / "scorecard", args.out)
    rq2_quality.main(args.runs / "grids" / "quality", args.runs / "quality", args.out)
    rq3_policy.main(args.runs / "grids" / "main", args.runs / "grids" / "sensitivity", args.out)
    checksums(args.out)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
