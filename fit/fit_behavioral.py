"""Fit the behavioral backend (MNL + GBT) and write a versioned model directory.

    uv run python fit/fit_behavioral.py --seed 0            # -> models/behavioral/truth_s0
    uv run python fit/fit_behavioral.py --seed 0 -o truth.facts.experience=flipped --out ...

The simulation only loads the result (``backend.name=behavioral``,
``backend.behavioral.model_dir=...``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from gye_abm.backends.fit_truth import fit_on_truth
from gye_abm.config import load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0, help="truth scenario seed")
    ap.add_argument("-o", "--set", action="append", default=[], dest="overrides")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--no-gbt", action="store_true")
    args = ap.parse_args()
    cfg = load_config(overrides=[*args.overrides, f"seed={args.seed}"])
    out = args.out or Path(f"models/behavioral/truth_s{args.seed}")
    models, *_ = fit_on_truth(cfg, gbt=not args.no_gbt, out=out)
    renderer = models.meta["renderer_version"]
    print(f"wrote {out} (model_version {models.version}, renderer {renderer})")
    print(
        f"  mitigation: {models.mit.n_obs} rows, converged={models.mit.converged}; "
        f"event: {models.event.n_obs} vignettes, converged={models.event.converged}; "
        f"delay sigma={models.delay.sigma:.3f}"
    )


if __name__ == "__main__":
    main()
