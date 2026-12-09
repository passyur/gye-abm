"""M7 acceptance: does the trained RL policy beat the rule baseline on reward?

    uv run python analysis/rl_eval.py -c configs/train/ppo_small.yaml

For every evaluation seed (``eval_seeds``; never used in training) this runs the
same world with the rule baseline, the random backend, the behavioral backend
(if a fitted model exists) and each trained policy (one per training seed),
both sampled (the default) and greedy. Every run records the same
per-household reward (``Config.reward``), so the comparison is like for like.

Writes ``runs/rl_eval/``:

* ``runs.csv``                    one row per (backend, policy, eval seed)
* ``vs_rules.csv``                each policy against rules, per eval seed
* ``training_seed_variance.csv``  spread of the result across training seeds

Passes when every trained policy (sampled) beats rules on every eval seed.

RL is a normative benchmark: it learns what is optimal under the reward, not what
people do.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import polars as pl

from gye_abm.rl.policy import FRAMING
from gye_abm.rl.ppo import load_ppo_config

KEEP = (
    "reward_total",
    "reward_per_household_year",
    "reward_structure",
    "reward_harm",
    "reward_mitigation",
    "reward_evacuation",
    "reward_premium",
    "reward_move",
    "reward_risk",
    "harm_proxy",
    "structures_destroyed",
    "timely_share",
    "ds_share_mean",
    "private_mitigation_spend",
)


def _run(job: dict[str, Any]) -> dict[str, Any]:
    from gye_abm.config import load_config
    from gye_abm.model import GYEModel

    cfg = load_config(job["env_configs"], [*job["env_overrides"], *job["overrides"]])
    t0 = time.perf_counter()
    m = GYEModel(cfg)
    m.run()
    s = m.recorder.summary()
    return {
        "eval_seed": job["seed"],
        "backend": job["label"],
        "train_seed": job["train_seed"],
        "mode": job["mode"],
        **{k: s.get(k) for k in KEEP},
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-c", "--config", default="configs/train/ppo_small.yaml")
    ap.add_argument("--models", type=Path, default=Path("models/rl"))
    ap.add_argument("--out", type=Path, default=Path("runs/rl_eval"))
    ap.add_argument("--behavioral", default="models/behavioral/truth_s0")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args(argv)
    ppo = load_ppo_config(args.config)
    base = {
        "env_configs": ppo.env_configs,
        "env_overrides": [*ppo.env_overrides, f"time.years={ppo.eval_years}"],
    }

    jobs: list[dict[str, Any]] = []
    for seed in ppo.eval_seeds:
        common = {**base, "seed": seed}
        for label in ("rules", "random"):
            jobs.append(
                {
                    **common,
                    "label": label,
                    "train_seed": None,
                    "mode": None,
                    "overrides": [f"seed={seed}", f"backend.name={label}"],
                }
            )
        if Path(args.behavioral, "manifest.json").exists():
            jobs.append(
                {
                    **common,
                    "label": "behavioral",
                    "train_seed": None,
                    "mode": None,
                    "overrides": [
                        f"seed={seed}",
                        "backend.name=behavioral",
                        f"backend.behavioral.model_dir={args.behavioral}",
                    ],
                }
            )
        for ts in ppo.train_seeds:
            model_dir = args.models / f"{ppo.name}_s{ts}"
            if not (model_dir / "manifest.json").exists():
                raise SystemExit(f"missing trained policy {model_dir}: run `make train-rl` first")
            for mode in ("sampled", "greedy"):
                jobs.append(
                    {
                        **common,
                        "label": "rl",
                        "train_seed": ts,
                        "mode": mode,
                        "overrides": [
                            f"seed={seed}",
                            "backend.name=rl",
                            f"backend.rl.model_dir={model_dir}",
                            f"backend.rl.deterministic={'true' if mode == 'greedy' else 'false'}",
                        ],
                    }
                )

    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(_run, jobs))
    runs = pl.DataFrame(rows, infer_schema_length=None).sort(
        "eval_seed", "backend", "train_seed", "mode", nulls_last=True
    )
    args.out.mkdir(parents=True, exist_ok=True)
    runs.write_csv(args.out / "runs.csv")

    rules = runs.filter(pl.col("backend") == "rules").select(
        "eval_seed", pl.col("reward_total").alias("rules_reward")
    )
    rl = runs.filter(pl.col("backend") == "rl").join(rules, on="eval_seed")
    vs = rl.select(
        "train_seed",
        "mode",
        "eval_seed",
        "reward_total",
        "rules_reward",
        (pl.col("reward_total") - pl.col("rules_reward")).alias("diff"),
        (pl.col("reward_total") > pl.col("rules_reward")).alias("beats_rules"),
    ).sort("mode", "train_seed", "eval_seed")
    vs.write_csv(args.out / "vs_rules.csv")

    per_policy = vs.group_by("mode", "train_seed").agg(
        pl.col("beats_rules").sum().alias("wins"),
        pl.len().alias("n_eval_seeds"),
        pl.col("reward_total").mean().alias("mean_reward"),
        pl.col("diff").mean().alias("mean_gain_over_rules"),
        pl.col("diff").min().alias("min_gain_over_rules"),
    )
    variance = (
        per_policy.group_by("mode")
        .agg(
            pl.len().alias("n_training_seeds"),
            pl.col("mean_reward").mean().alias("mean_reward"),
            pl.col("mean_reward").std().alias("sd_across_training_seeds"),
            pl.col("mean_reward").min().alias("worst_training_seed"),
            pl.col("mean_reward").max().alias("best_training_seed"),
            pl.col("wins").sum().alias("wins"),
            pl.col("n_eval_seeds").sum().alias("comparisons"),
        )
        .with_columns(
            (pl.col("sd_across_training_seeds") / pl.col("mean_reward").abs()).alias("cv")
        )
        .sort("mode")
    )
    variance.write_csv(args.out / "training_seed_variance.csv")

    pl.Config.set_tbl_rows(60)
    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_width_chars(200)
    print(FRAMING)
    print("\nMean over eval seeds (reward in $; higher is better):")
    print(
        runs.group_by("backend", "mode")
        .agg(
            pl.col("reward_total").mean().round(0),
            pl.col("reward_per_household_year").mean().round(0),
            pl.col("harm_proxy").mean(),
            pl.col("structures_destroyed").mean(),
        )
        .sort("reward_total", descending=True)
    )
    print("\nEach policy against rules:")
    print(per_policy.sort("mode", "train_seed"))
    print("\nSpread across training seeds:")
    print(variance)
    sampled = per_policy.filter(pl.col("mode") == "sampled")
    ok = bool((sampled["wins"] == sampled["n_eval_seeds"]).all())
    print(
        f"\nM7 acceptance: every trained policy beats rules on all {len(ppo.eval_seeds)} "
        f"eval seeds: {'PASS' if ok else 'FAIL'}"
    )
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
