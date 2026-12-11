"""Fit the behavioral backend (MNL + GBT) and write a versioned model directory.

    uv run python fit/fit_behavioral.py --seed 0            # -> models/behavioral/truth_s0
    uv run python fit/fit_behavioral.py --seed 0 -o truth.facts.experience=flipped --out ...
    uv run python fit/fit_behavioral.py --survey surveys/my_town    # real data, see docs/survey.md

The simulation only loads the result (``backend.name=behavioral``,
``backend.behavioral.model_dir=...``). With ``--survey``, ``--seed`` decides who is held
out for scoring (``analysis/survey_score.py``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from gye_abm.backends.fit_truth import fit_on_truth
from gye_abm.config import load_config
from gye_abm.survey import fit_on_survey, reach_overrides, read_survey


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0, help="truth scenario (or held-out split) seed")
    ap.add_argument("--survey", type=Path, default=None, help="folder of survey tables")
    ap.add_argument("-o", "--set", action="append", default=[], dest="overrides")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--no-gbt", action="store_true")
    args = ap.parse_args()
    cfg = load_config(overrides=[*args.overrides, f"seed={args.seed}"])
    if args.survey is None:
        out = args.out or Path(f"models/behavioral/truth_s{args.seed}")
        models, *_ = fit_on_truth(cfg, gbt=not args.no_gbt, out=out)
    else:
        data = read_survey(args.survey)
        out = args.out or Path(f"models/behavioral/survey_{data.meta['name']}_s{args.seed}")
        models = fit_on_survey(data, cfg, gbt=not args.no_gbt, out=out)
    renderer = models.meta["renderer_version"]
    print(f"wrote {out} (model_version {models.version}, renderer {renderer})")
    print(
        f"  mitigation: {models.mit.n_obs} rows, converged={models.mit.converged}; "
        f"event: {models.event.n_obs} vignettes, converged={models.event.converged}; "
        f"delay sigma={models.delay.sigma:.3f}"
    )
    if args.survey is not None:
        print("What this survey cannot tell the model:")
        for x in models.meta["limits"] or ["(nothing: it covers every question)"]:
            print(f"  - {x}")
        if reach := reach_overrides(data):
            print("Warnings reached this share of people. To use it, add to every run you compare:")
            print("  " + " ".join(f"-o {x}" for x in reach))


if __name__ == "__main__":
    main()
