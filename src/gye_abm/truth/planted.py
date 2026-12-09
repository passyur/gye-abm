"""Planted-error check (validation protocol step 4).

Flip one stylized fact in the truth model, regenerate the data on the same seed,
and confirm the fact suite catches it. If a flipped fact still passes, the
validation has no power and its results mean nothing.

Two outcomes are reported per planted error:

* ``caught``      the flipped fact's suite status is ``fail``
* ``reversed``    at least one of its checks is significant in the *opposite*
  direction (stronger evidence than a merely weak effect)

``false_alarms`` lists other facts that failed alongside it, a specificity check:
flipping one fact should not knock out unrelated ones.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

from gye_abm.config import STYLIZED_FACTS, Config
from gye_abm.truth.facts import SuiteResult, run_suite
from gye_abm.truth.model import generate


@dataclass
class PlantedResult:
    fact: str
    mode: str  # flipped | off
    caught: bool
    reversed: bool
    false_alarms: list[str]
    suite: SuiteResult


def _with_fact(cfg: Config, fact: str | None, mode: str) -> Config:
    if fact is None:
        return cfg
    facts = {**cfg.truth.facts, fact: mode}
    return cfg.model_copy(update={"truth": cfg.truth.model_copy(update={"facts": facts})})


def _job(args: tuple[Config, str | None, str, int | None]) -> tuple[str | None, SuiteResult]:
    cfg, fact, mode, reps = args
    c = _with_fact(cfg, fact, mode)
    _, data = generate(c)
    return fact, run_suite(data.tables, c, reps=reps)


def planted_error_check(
    cfg: Config,
    *,
    mode: str = "flipped",
    reps: int | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    """Run the baseline suite plus one planted error per fact."""
    jobs: list[tuple[Config, str | None, str, int | None]] = [(cfg, None, "on", reps)]
    jobs += [(cfg, f, mode, reps) for f in STYLIZED_FACTS]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = dict(ex.map(_job, jobs))
    baseline = results.pop(None)
    planted = []
    for f in STYLIZED_FACTS:
        s = results[f]
        planted.append(
            PlantedResult(
                fact=f,
                mode=mode,
                caught=s.status(f) == "fail",
                reversed=any(c.opposite for c in s.facts[f].checks),
                false_alarms=[
                    g for g in STYLIZED_FACTS if g != f and s.status(g) != baseline.status(g)
                ],
                suite=s,
            )
        )
    return {
        "baseline": baseline,
        "baseline_all_pass": all(baseline.status(f) == "pass" for f in STYLIZED_FACTS),
        "planted": planted,
        "all_caught": all(p.caught for p in planted),
    }
