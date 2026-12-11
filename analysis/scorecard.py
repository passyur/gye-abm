"""Cross-paradigm scorecard: every backend on the same axes, seeds and world.

    uv run python analysis/scorecard.py                      # run missing cells, report
    uv run python analysis/scorecard.py --backends rules rl_s0
    uv run python analysis/scorecard.py --skip-family llm    # everything but the LLM
    uv run python analysis/scorecard.py --report-only

Cells (one backend on one seed and axis) are cached under ``{out}/cells``; a
cell reruns only when its spec changes or with ``--force``. The report always
covers every cached cell in the config, so slow backends can be added later.

Writes ``{out}/scorecard.md`` (the table), ``scorecard.csv`` (one row per
backend), ``metrics.csv`` (every cell metric), ``facts.csv`` and
``expectations.csv`` (per-fact and per-policy detail).

SYNTHETIC GROUND TRUTH on the survey axis (favours the MNL backend, same model
family); RL is a normative benchmark. See the caveats printed with the table.
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from concurrent.futures import as_completed
from pathlib import Path
from typing import Any

import polars as pl

from gye_abm.metrics.scorecard import (
    build_report,
    cell_done,
    load_cells,
    load_scorecard_config,
    plan_cells,
    prepare_cell,
    run_cell,
    save_cell,
)
from gye_abm.parallel import process_pool

log = logging.getLogger("scorecard")


def _job(cell: dict[str, Any]) -> tuple[dict[str, Any], dict[str, pl.DataFrame], float]:
    t0 = time.perf_counter()
    return cell, run_cell(cell), time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-c", "--config", default="configs/scorecard/default.yaml")
    ap.add_argument("--out", type=Path, default=Path("runs/scorecard"))
    ap.add_argument("--backends", nargs="+", default=None, help="Only these backend labels.")
    ap.add_argument("--skip-family", nargs="+", default=[], help="Skip these families.")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--force", action="store_true", help="Rerun cached cells.")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(message)s")
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")

    sc = load_scorecard_config(args.config)
    every = plan_cells(sc)
    if not args.report_only:
        only = args.backends or [
            lb for lb, s in sc.backends.items() if s.family not in args.skip_family
        ]
        todo = [c for c in plan_cells(sc, only) if args.force or not cell_done(args.out, c)]
        log.info("%d cells to run (%d planned in total)", len(todo), len(every))
        for c in todo:
            prepare_cell(c)
        # Serial: the LLM (one local model server) and the policy axis (its own pool).
        serial = [c for c in todo if c["family"] == "llm" or c["axis"] == "policy"]
        pooled = [c for c in todo if c not in serial]
        if pooled:
            with process_pool(args.jobs) as ex:
                futs = [ex.submit(_job, c) for c in pooled]
                for f in as_completed(futs):
                    cell, frames, secs = f.result()
                    save_cell(args.out, cell, frames)
                    log.info("done %s (%.1fs)", cell["file"], secs)
        for c in serial:
            t0 = time.perf_counter()
            save_cell(args.out, c, run_cell(c, workers=args.jobs))
            log.info("done %s (%.1fs)", c["file"], time.perf_counter() - t0)

    metrics = load_cells(args.out, every, "metrics")
    if metrics is None:
        raise SystemExit(f"no cached cells under {args.out}/cells: run without --report-only")
    missing = [c["file"] for c in every if not cell_done(args.out, c)]
    wide, md = build_report(sc, metrics)
    if missing:
        md += [f"Not run yet: {len(missing)} cell(s), e.g. `{missing[0]}`.", ""]
    args.out.mkdir(parents=True, exist_ok=True)
    metrics.write_csv(args.out / "metrics.csv")
    wide.write_csv(args.out / "scorecard.csv")
    for name in ("facts", "expectations"):
        detail = load_cells(args.out, every, name)
        if detail is not None:
            detail.write_csv(args.out / f"{name}.csv")
    (args.out / "scorecard.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
