"""M5 acceptance: does the fitted MNL recover the truth's coefficient signs on held-out data?

    uv run python analysis/behavioral_recovery.py --seeds 0 1 2

Per truth seed:

1. Fit MNL + GBT on the fit split (written to ``models/behavioral/truth_s{seed}``).
2. **Fitted signs**: every mapped MNL coefficient against the truth coefficient.
3. **Held-out effect recovery**: each backend answers the held-out respondents'
   survey (through ``decide_batch`` and the real action masks); the same MNL is
   re-fit to those answers and its signs compared with the truth.
4. Stylized-fact suite and distribution match (JSD, Wasserstein) on the same
   held-out answers, for every backend.

SYNTHETIC GROUND TRUTH: a pipeline and recovery test, not evidence of realism.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from gye_abm.backends import BehavioralBackend, RandomBackend, RuleBackend
from gye_abm.backends.base import BaseBackend
from gye_abm.backends.behavioral_models import fit_models
from gye_abm.backends.fit_truth import fit_on_truth
from gye_abm.config import Config, load_config
from gye_abm.metrics.recovery import distribution_match, sign_recovery
from gye_abm.truth.bridge import answer_with_backend
from gye_abm.truth.facts import run_suite
from gye_abm.truth.model import TruthModel

CAVEAT = (
    "Synthetic ground truth: a pipeline and recovery test, not evidence that any "
    "backend is realistic."
)


def backends(cfg: Config, model_dir: Path) -> dict[str, BaseBackend]:
    rules = RuleBackend(cfg.backend.rules, smoke_radius=cfg.event.smoke_radius)
    return {
        "behavioral_mnl": BehavioralBackend.from_dir(model_dir, variant="mnl", fallback=rules),
        "behavioral_gbt": BehavioralBackend.from_dir(model_dir, variant="gbt", fallback=rules),
        "rules": rules,
        "random": RandomBackend(),
    }


def run_seed(cfg: Config, out: Path, reps: int | None) -> tuple[pl.DataFrame, ...]:
    model_dir = Path(f"models/behavioral/truth_s{cfg.seed}")
    models, design, truth_all, test_ids = fit_on_truth(cfg, out=model_dir)
    truth = truth_all.subset(test_ids)
    tm = TruthModel(cfg).coef
    income = list(cfg.costs.income_by_band)
    tag = [pl.lit(cfg.seed).alias("seed")]

    signs = [sign_recovery(models, tm).with_columns(*tag, pl.lit("fit_split").alias("source"))]
    facts, dists = [], []
    test_design = design.subset(test_ids)
    sources = {
        "truth": truth,
        **{
            name: answer_with_backend(be, test_design, cfg)
            for name, be in backends(cfg, model_dir).items()
        },
    }
    for name, data in sources.items():
        data.validate().raise_if_failed()
        refit = fit_models(data.tables, income, gbt=False)
        signs.append(
            sign_recovery(refit, tm).with_columns(*tag, pl.lit(f"heldout_{name}").alias("source"))
        )
        facts.append(
            run_suite(data.tables, cfg, reps=reps)
            .to_frame()
            .with_columns(*tag, pl.lit(name).alias("source"))
        )
        if name != "truth":
            dists.append(
                distribution_match(
                    data.tables, truth.tables, cfg.truth.delay_probe_ticks * cfg.event.tick_minutes
                ).with_columns(*tag, pl.lit(name).alias("source"))
            )
    return pl.concat(signs), pl.concat(facts), pl.concat(dists)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("-o", "--set", action="append", default=[], dest="overrides")
    ap.add_argument("--out", type=Path, default=Path("runs/behavioral_recovery"))
    args = ap.parse_args()
    parts = [
        run_seed(load_config(overrides=[*args.overrides, f"seed={s}"]), args.out, args.reps)
        for s in args.seeds
    ]
    signs, facts, dists = (pl.concat([p[i] for p in parts]) for i in range(3))
    args.out.mkdir(parents=True, exist_ok=True)
    signs.write_csv(args.out / "signs.csv")
    facts.write_csv(args.out / "facts.csv")
    dists.write_csv(args.out / "distribution.csv")

    summary = (
        signs.filter(pl.col("match").is_not_null())
        .group_by("source", maintain_order=True)
        .agg(
            pl.col("match").sum().alias("signs_match"),
            pl.len().alias("checked"),
            pl.col("match").not_().and_(pl.col("significant")).sum().alias("wrong_and_signif"),
        )
    )
    fact_tbl = (
        facts.select("seed", "source", "fact", "fact_status")
        .unique()
        .group_by("source", "fact")
        .agg((pl.col("fact_status") == "pass").sum().alias("seeds_pass"))
        .pivot(on="source", index="fact", values="seeds_pass")
    )
    dist_tbl = (
        dists.filter(pl.col("group") == "all")
        .group_by("source", "metric")
        .agg(pl.col("value").mean().round(3))
        .pivot(on="metric", index="source", values="value")
        .sort("source")
    )
    with pl.Config(tbl_rows=60, tbl_width_chars=200, fmt_str_lengths=40):
        print(summary)
        print(
            signs.filter(pl.col("match").not_()).select(
                "seed", "source", "fitted", "truth", "estimate", "se", "significant"
            )
        )
        print(f"facts passed (of {len(args.seeds)} seeds):")
        print(fact_tbl)
        print("distribution match vs truth on held-out respondents (mean over seeds):")
        print(dist_tbl)
    mnl = signs.filter(pl.col("source").is_in(["fit_split", "heldout_behavioral_mnl"]))
    ok = bool(mnl.filter(pl.col("match").is_not_null())["match"].all())
    print("M5 SIGN RECOVERY: PASS" if ok else "M5 SIGN RECOVERY: FAIL")
    print(CAVEAT)


if __name__ == "__main__":
    main()
