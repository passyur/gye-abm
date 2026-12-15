"""Train the RL backend (M7): parameter-shared PPO on the PettingZoo env.

    uv run python train/train_rl.py -c configs/train/ppo_small.yaml --train-seed 0
    uv run python train/train_rl.py -c configs/train/ppo_small.yaml --train-seed 1 \\
        -o iterations=200 -o workers=32          # on HPC: see hpc/train_rl.slurm

Writes ``{out}/{name}_s{seed}/``: ``policy.npz`` + ``manifest.json`` (what the
RL backend loads), ``history.csv`` (one row per PPO iteration) and
``checkpoints/``. RL is a normative benchmark: optimal under the reward, not a
model of what people do.
"""

from __future__ import annotations

import argparse
import logging
import platform
import time
from pathlib import Path

from gye_abm.parallel import configure_worker_threads

configure_worker_threads()  # rollout workers inherit this: one core each

import polars as pl  # noqa: E402

from gye_abm.manifest import package_versions  # noqa: E402
from gye_abm.rl.ppo import load_ppo_config, resolve_torch_device, train  # noqa: E402
from gye_abm.run import setup_logging  # noqa: E402

log = logging.getLogger("gye_abm.train")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-c", "--config", default="configs/train/ppo_small.yaml")
    ap.add_argument("-o", "--set", action="append", default=[], dest="overrides")
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument(
        "--device",
        default=None,
        help="cpu (default; reproduces shipped policies) | auto | cuda | cuda:N | mps",
    )
    ap.add_argument("--out", type=Path, default=Path("models/rl"))
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)
    setup_logging(args.log_level)
    overrides = list(args.overrides)
    if args.device is not None:
        overrides.append(f"device={args.device}")
    cfg = load_ppo_config(args.config, overrides)
    out = args.out / f"{cfg.name}_s{args.train_seed}"
    out.mkdir(parents=True, exist_ok=True)
    dev = resolve_torch_device(cfg.device)
    log.info(
        "training %s (seed %d, device=%s, workers=%d) -> %s",
        cfg.name,
        args.train_seed,
        dev,
        cfg.workers,
        out,
    )
    t0 = time.perf_counter()

    def report(it: int, row: dict[str, object]) -> None:
        log.info(
            "iter %d/%d  reward/hh-yr %.0f  harm %.2f  destroyed %.1f  ds %.2f  "
            "ent(home %.2f tour %.2f)  rollout %.1fs update %.1fs",
            it,
            cfg.iterations,
            row.get("reward_per_household_year") or float("nan"),
            row.get("harm_proxy") or 0.0,
            row.get("structures_destroyed") or 0.0,
            row.get("ds_share_final") or 0.0,
            row.get("ent_homeowner") or float("nan"),
            row.get("ent_tourist") or float("nan"),
            row["rollout_s"],
            row["update_s"],
        )

    pols, history = train(cfg, args.train_seed, out, on_iteration=report)
    pl.DataFrame(history, infer_schema_length=None).write_csv(out / "history.csv")
    pols.save(
        out,
        extra={
            "trained_seconds": round(time.perf_counter() - t0, 1),
            "hostname": platform.node(),
            "packages": package_versions(),
            "history_tail": history[-5:],
        },
    )
    log.info("saved %s in %.0fs", out, time.perf_counter() - t0)


if __name__ == "__main__":
    main()
