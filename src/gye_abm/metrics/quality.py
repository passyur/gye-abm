"""RQ2 probes: ask a backend about the same situations again, or about altered ones.

* **Battery**: real observations from simulated years (fires, mitigation, insurance,
  moving), taken from runs with random decisions so no backend is on home ground.
  Only first decisions in a fire are used: later ones depend on a backend's memory.
* **Consistency**: how often two independent answers to the same observation match.
* **Counterfactual flips**: change one attribute, keep the random numbers, and count
  how often the answer changes. Attributes the synthetic truth ignores should not
  move it ("irrelevant"); one the truth uses should ("relevant", a check that the
  probe can detect anything at all).

Consistency is not a virtue in itself. Real people are noisy, and a rule that always
answers the same wrong thing is perfectly consistent.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import polars as pl

from gye_abm.agents.actions import ActionMask, DecisionKind
from gye_abm.agents.observation import Observation
from gye_abm.backends.base import BaseBackend, RngArg, check_decision
from gye_abm.backends.simple import RandomBackend
from gye_abm.config import Config

Case = tuple[Observation, ActionMask]
Alter = Callable[[Observation], Observation]


class _Tape(RandomBackend):
    """Random decisions, keeping every real choice it was asked to make."""

    def __init__(self) -> None:
        self.cases: list[Case] = []
        self._seen: set[tuple[Any, ...]] = set()

    def decide_batch(
        self, obs: list[Observation], masks: list[ActionMask], rng: RngArg
    ) -> list[Any]:
        for o, m in zip(obs, masks, strict=True):
            k = (o.agent_id, o.kind, o.year, o.event_index)
            if len(m) > 1 and k not in self._seen:
                self._seen.add(k)
                self.cases.append((o, m))
        return super().decide_batch(obs, masks, rng)


def battery(cfgs: Sequence[Config], per_kind: int, seed: int = 0) -> list[Case]:
    """``per_kind`` situations of each decision kind, spread evenly over agent types."""
    from gye_abm.model import GYEModel

    cases: list[Case] = []
    for cfg in cfgs:
        tape = _Tape()
        GYEModel(cfg, backend=tape).run()
        cases += tape.cases
    g = np.random.default_rng(seed)
    out: list[Case] = []
    for kind in DecisionKind:
        of_kind = [c for c in cases if c[0].kind is kind]
        types = sorted({c[0].profile.agent_type for c in of_kind})
        for i, t in enumerate(types):
            pool = [c for c in of_kind if c[0].profile.agent_type == t]
            n = per_kind // len(types) + (i < per_kind % len(types))
            out += [pool[j] for j in g.choice(len(pool), size=min(n, len(pool)), replace=False)]
    return out


def ask(
    backend: BaseBackend, cases: Sequence[Case], reps: int, seed: int, *, first_id: int = 10**7
) -> np.ndarray:
    """(reps, cases) answers as action names. Every question comes from a household the
    backend has not met, so no memory carries over; its generator depends only on
    (seed, rep, case), so altered questions can be asked with the same luck."""
    out = np.empty((reps, len(cases)), dtype=object)
    by_year: dict[tuple[DecisionKind, int], list[int]] = {}
    for i, (o, _) in enumerate(cases):
        by_year.setdefault((o.kind, o.year), []).append(i)
    for r in range(reps):
        for idx in by_year.values():  # as in the sim: one kind and year per batch
            obs = [replace(cases[i][0], agent_id=first_id + r * len(cases) + i) for i in idx]
            masks = [cases[i][1] for i in idx]
            rngs = [np.random.default_rng([seed, r, i]) for i in idx]
            for i, m, d in zip(idx, masks, backend.decide_batch(obs, masks, rngs), strict=True):
                out[r, i] = str(check_decision(d, m, backend.name).action)
    return out


def agreement(answers: np.ndarray) -> np.ndarray:
    """Per case: the chance that two different repeats gave the same answer."""
    R = answers.shape[0]
    if R < 2:
        raise ValueError("need at least two repeats")
    out = []
    for col in answers.T:
        _, n = np.unique(col.astype(str), return_counts=True)
        out.append(float((n * (n - 1)).sum() / (R * (R - 1))))
    return np.array(out)


def profile_change(**kw: Any) -> Alter:
    return lambda o: replace(o, profile=replace(o.profile, **kw))


# attribute -> (group, low version, high version). "irrelevant": the synthetic truth gives
# it no weight, so a backend that moves with it has picked up something that is not there.
ALTERATIONS: dict[str, tuple[str, Alter, Alter]] = {
    "years_in_area": (
        "irrelevant",
        profile_change(years_in_area=1.0),
        profile_change(years_in_area=30.0),
    ),
    "household_size": (
        "irrelevant",
        profile_change(hh_size=1, group_size=1),
        profile_change(hh_size=5, group_size=5),
    ),
    "risk_perception": (
        "relevant",
        profile_change(risk_perception=1.0),
        profile_change(risk_perception=5.0),
    ),
}


def applies(item: str, case: Case) -> bool:
    """Prompts state how long someone has lived here for homeowners only."""
    return item != "years_in_area" or case[0].profile.agent_type == "homeowner"


def flips(
    backend: BaseBackend, cases: Sequence[Case], lo: Alter, hi: Alter, reps: int, seed: int
) -> np.ndarray:
    """Per case: how often the answer differs between the two versions, same luck."""
    a = ask(backend, [(lo(o), m) for o, m in cases], reps, seed)
    b = ask(backend, [(hi(o), m) for o, m in cases], reps, seed, first_id=2 * 10**7)
    return np.asarray((a != b).mean(axis=0), dtype=float)


def summarize(values: np.ndarray, cases: Sequence[Case], **tags: Any) -> pl.DataFrame:
    """Mean with a bootstrap interval over cases, overall and by decision kind."""
    kinds = np.array([str(o.kind) for o, _ in cases])
    g = np.random.default_rng(0)
    rows = []
    for k in ["all", *[str(x) for x in DecisionKind if str(x) in set(kinds)]]:
        v = values if k == "all" else values[kinds == k]
        b = v[g.integers(0, len(v), (2000, len(v)))].mean(axis=1)
        rows.append(
            {
                **tags,
                "kind": k,
                "value": float(v.mean()),
                "ci_lo": float(np.percentile(b, 2.5)),
                "ci_hi": float(np.percentile(b, 97.5)),
                "n_cases": len(v),
            }
        )
    return pl.DataFrame(rows)
