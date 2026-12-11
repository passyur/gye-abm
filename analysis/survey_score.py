"""Score decision backends on a survey's held-out respondents.

    uv run python fit/fit_behavioral.py --survey surveys/my_town
    uv run python analysis/survey_score.py --survey surveys/my_town

Every backend answers the questions the held-out people were asked. Reading the table:

* ``people``: the rest of the sample against the held-out people. Its distances are what
  sampling alone leaves, so no backend can be expected to beat them by much.
* ``event_logloss``: surprise at the held-out evacuation choices (lower is better), for
  models that give probabilities. ``shares_only`` is the simplest model there is: how
  often each choice was made, ignoring the situation. A useful model beats it.
* ``same_*``: share of single answers that equal the person's own.
* ``effects``: of the effects the held-out people show clearly, how many have the same
  sign in the backend's answers.

Pass the same ``--seed`` and ``-o`` settings as when fitting.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from gye_abm.backends import make_backend
from gye_abm.config import STYLIZED_FACTS, load_config
from gye_abm.survey import context_mismatches, read_survey, score_on_survey, survey_limits

COLUMNS = {
    "jsd_event_choice": "event choice distance",
    "wasserstein_delay_min": "delay distance (min)",
    "jsd_mitigation_year": "mitigation distance",
    "event_logloss": "event logloss",
    "insurance_logloss": "insurance logloss",
    "moving_logloss": "moving logloss",
    "same_event_choice": "same event choice",
    "same_mitigation_answer": "same mitigation",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--survey", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=None, help="fitted model directory")
    ap.add_argument(
        "--backends",
        nargs="+",
        default=["behavioral_mnl", "behavioral_gbt", "rules", "random"],
        help="backend names; behavioral_mnl and behavioral_gbt use --model",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reps", type=int, default=None, help="bootstrap repetitions")
    ap.add_argument("-o", "--set", action="append", default=[], dest="overrides")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    data = read_survey(args.survey)
    name = data.meta["name"]
    model = args.model or Path(f"models/behavioral/survey_{name}_s{args.seed}")
    base = [*args.overrides, f"seed={args.seed}"]
    backends = {}
    for b in args.backends:
        ov = [f"backend.name={b}"]
        if b.startswith("behavioral_"):
            ov = [
                "backend.name=behavioral",
                f"backend.behavioral.variant={b.removeprefix('behavioral_')}",
                f"backend.behavioral.model_dir={model}",
            ]
        backends[b] = make_backend(load_config(overrides=[*base, *ov]))
    try:
        s = score_on_survey(data, load_config(overrides=base), backends, reps=args.reps)
    finally:
        for be in backends.values():
            be.close()

    out = args.out or Path("runs/survey_score") / name
    out.mkdir(parents=True, exist_ok=True)
    s.metrics.write_csv(out / "metrics.csv")
    s.facts.write_csv(out / "facts.csv")
    s.effects.write_csv(out / "effects.csv")

    wide = s.metrics.pivot(on="metric", index="source", values="value")
    table = wide.select(
        "source",
        *(pl.col(c).round(3).alias(n) for c, n in COLUMNS.items() if c in wide.columns),
        pl.format(
            "{}/{}", pl.col("facts_pass").cast(int), pl.col("facts_testable").cast(int)
        ).alias("facts"),
        pl.format(
            "{}/{}", pl.col("effects_same_sign").cast(int), pl.col("effects_clear").cast(int)
        ).alias("effects"),
    )
    facts = (
        s.facts.select("source", "fact", "fact_status")
        .unique(maintain_order=True)
        .pivot(on="source", index="fact", values="fact_status")
        .sort(pl.col("fact").replace_strict({f: i for i, f in enumerate(STYLIZED_FACTS)}))
    )
    print(f"survey {name}: {s.n_fit} people to fit, {s.n_test} held out")
    with pl.Config(tbl_rows=50, tbl_cols=20, tbl_width_chars=220, tbl_hide_dataframe_shape=True):
        print(table)
        print(facts)
    print("What this survey cannot tell a model fitted to it:")
    for x in [*survey_limits(data), *context_mismatches(data)] or ["(nothing)"]:
        print(f"  - {x}")
    print(f"full tables: {out}")


if __name__ == "__main__":
    main()
