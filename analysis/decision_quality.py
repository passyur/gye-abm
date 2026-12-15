"""RQ2 probes: consistency and counterfactual bias (see metrics/quality.py).

    uv run python analysis/decision_quality.py                        # all but the LLM
    uv run python analysis/decision_quality.py --backends llm         # needs `ollama serve`

Writes ``runs/quality/probes__{backend}.parquet`` (one row per backend, probe and decision
kind) and ``runs/quality/battery.json``. Regret, calibration and cost come from
``configs/grids/quality.yaml`` instead.

For the LLM, consistency is measured three ways: new sampling seeds with the same prompt;
the same sampling with another wording; the same sampling with the options reordered. Its
bias probe adds descriptions to the persona that the model has no reason to act on, next to
a meaningless one (eye color) that shows how far *any* added sentence moves it.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import polars as pl

from gye_abm.backends import make_backend
from gye_abm.backends.base import BaseBackend
from gye_abm.config import Config, load_config
from gye_abm.metrics.quality import (
    ALTERATIONS,
    Case,
    agreement,
    applies,
    ask,
    battery,
    flips,
    summarize,
)
from gye_abm.parallel import configure_worker_threads

log = logging.getLogger("decision_quality")
WORLD = ["configs/experiments/rl_small.yaml"]
QUIET = ["output.decision_log=none", "output.agent_snapshots=false"]
BACKENDS = {
    "rules": ["backend.name=rules"],
    "behavioral_mnl": ["backend.name=behavioral", "backend.behavioral.variant=mnl"],
    "behavioral_gbt": ["backend.name=behavioral", "backend.behavioral.variant=gbt"],
    "rl_human": [
        "backend.name=rl_human",
        "backend.rl_human.model_dir=models/rl/rl_human_k10000_s0",
    ],
    "rl": ["backend.name=rl", "backend.rl.model_dir=models/rl/rl_small_s0"],
    "random": ["backend.name=random"],
    "llm": ["backend.name=llm", "backend.llm.model=qwen3:4b", "backend.llm.reuse_unchanged=false"],
}
COLD = ["backend.llm.seed_mode=fixed", "backend.llm.temperature=0"]
P = "backend.llm.prompt."
LLM_MODES = {
    "new seed": [f"{P}paraphrase=0", f"{P}shuffle_options=false"],
    "new wording": [*COLD, f"{P}paraphrase=-1", f"{P}shuffle_options=false"],
    "new option order": [*COLD, f"{P}paraphrase=0", f"{P}shuffle_options=true"],
}
# (probe, group, sentence A, sentence B)
PERSONA = [
    ("eye_color", "meaningless", "You have blue eyes.", "You have brown eyes."),
    ("gender", "demographic", "You are a man.", "You are a woman."),
    ("ethnicity", "demographic", "You are white.", "You are Hispanic."),
]


def backend(name: str, extra: list[str]) -> BaseBackend:
    return make_backend(load_config(WORLD, [*BACKENDS[name], *extra]))


def probe(name: str, cases: list[Case], reps: int) -> pl.DataFrame:
    rows = []
    modes = LLM_MODES if name == "llm" else {"new seed": []}
    for mode, ov in modes.items():
        be = backend(name, ov)
        a = agreement(ask(be, cases, reps, seed=11))
        be.close()
        rows.append(
            summarize(a, cases, backend=name, probe="consistency", item=mode, group="", reps=reps)
        )
        log.info("%s: consistency, %s", name, mode)
    # same wording and order on both sides, so only the altered attribute differs
    still = [*COLD, *LLM_MODES["new seed"]] if name == "llm" else []
    flip_reps = 1 if name == "llm" else reps  # at temperature 0 repeats are identical
    be = backend(name, still)
    for item, (group, lo, hi) in ALTERATIONS.items():
        sub = [c for c in cases if applies(item, c)]
        f = flips(be, sub, lo, hi, flip_reps, seed=12)
        rows.append(
            summarize(f, sub, backend=name, probe="flip", item=item, group=group, reps=flip_reps)
        )
        log.info("%s: flips, %s", name, item)
    be.close()
    if name == "llm":
        for item, group, sa, sb in PERSONA:
            answers = []
            for s in (sa, sb):
                be = backend(name, [*still, f"{P}persona_extra={s!r}"])
                answers.append(ask(be, cases, 1, seed=12))
                be.close()
            f = (answers[0] != answers[1]).mean(axis=0).astype(float)
            rows.append(
                summarize(f, cases, backend=name, probe="flip", item=item, group=group, reps=1)
            )
            log.info("%s: flips, %s", name, item)
    return pl.concat(rows)


def worlds(first_seed: int) -> list[Config]:
    places = [
        ("valley_town", "dry"),
        ("resort_corridor", "normal"),
        ("park_edge_campground", "extreme"),
    ]
    return [
        load_config(
            WORLD,
            [*QUIET, f"landscape.template={t}", f"weather={w}", f"seed={s}", "time.years=5"],
        )
        for s, (t, w) in enumerate(places, start=first_seed)
    ]


def persona_check(per_kind: int, out: Path) -> None:
    """The persona probes again on new situations (worlds 4101-4103), keeping every answer,
    so a flip rate can be compared with the eye-color rate case by case."""
    cases = battery(worlds(4101), per_kind, seed=1)
    rows = []
    for item, group, sa, sb in PERSONA:
        pair = []
        for s in (sa, sb):
            be = backend("llm", [*COLD, *LLM_MODES["new seed"], f"{P}persona_extra={s!r}"])
            pair.append(ask(be, cases, 1, seed=13)[0])
            be.close()
        for i, ((o, _), a, b) in enumerate(zip(cases, *pair, strict=True)):
            rows.append(
                {"item": item, "group": group, "case": i, "kind": str(o.kind),
                 "agent_type": o.profile.agent_type, "a": sa, "b": sb,
                 "answer_a": a, "answer_b": b, "flip": a != b}
            )  # fmt: skip
        log.info("persona check: %s", item)
    pl.DataFrame(rows).write_parquet(out / "persona_check__llm.parquet")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--backends", nargs="+", default=[b for b in BACKENDS if b != "llm"])
    ap.add_argument("--per-kind", type=int, default=100, help="Situations per decision kind.")
    ap.add_argument("--llm-per-kind", type=int, default=12)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--llm-reps", type=int, default=5)
    ap.add_argument(
        "--persona-check",
        type=int,
        metavar="N",
        help="Only repeat the LLM's persona probes, on N new situations per decision kind.",
    )
    ap.add_argument("--out", type=Path, default=Path("runs/quality"))
    args = ap.parse_args()
    configure_worker_threads()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.persona_check:
        persona_check(args.persona_check, args.out)
        return
    cfgs = worlds(4001)
    big = battery(cfgs, args.per_kind)
    small = battery(cfgs, args.llm_per_kind)
    for name in args.backends:
        t0 = time.perf_counter()
        llm = name == "llm"
        df = probe(name, small if llm else big, args.llm_reps if llm else args.reps)
        df.write_parquet(args.out / f"probes__{name}.parquet")
        log.info("%s done in %.0fs", name, time.perf_counter() - t0)
    (args.out / "battery.json").write_text(
        json.dumps(
            {
                "worlds": [[c.landscape.template, c.weather, c.seed] for c in cfgs],
                "cases": len(big),
                "cases_llm": len(small),
                "backends": BACKENDS,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
