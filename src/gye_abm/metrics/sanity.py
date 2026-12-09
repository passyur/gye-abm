"""Policy sanity test: does a backend move outcomes in each policy's expected direction?

The spec's "expected direction" column doubles as a sanity test. Every policy is
compared with baseline on the same seeds (paired; common random numbers), and a
backend responding in the wrong direction is flagged before any result is used.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from gye_abm.config import load_config
from gye_abm.model import GYEModel

CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs"

Metric = Callable[[dict[str, Any]], float | None]


def _m(key: str) -> Metric:
    return lambda s: s.get(key)


def _gap(a: str, b: str) -> Metric:
    def f(s: dict[str, Any]) -> float | None:
        x, y = s.get(a), s.get(b)
        return None if x is None or y is None else x - y

    return f


@dataclass(frozen=True)
class Expectation:
    policy: str
    metric: str
    direction: int  # +1 should rise vs baseline, -1 should fall
    fn: Metric
    note: str


EXPECTATIONS: list[Expectation] = [
    Expectation("subsidy", "ds_share_mean", +1, _m("ds_share_mean"), "more mitigation"),
    Expectation(
        "subsidy",
        "ds_share_mean_low_income",
        +1,
        _m("ds_share_mean_low_income"),
        "especially at low income",
    ),
    Expectation(
        "code", "ds_share_mean_homeowner", +1, _m("ds_share_mean_homeowner"), "higher floor"
    ),
    Expectation(
        "code",
        "owner_minus_renter_ds",
        +1,
        _gap("ds_share_mean_homeowner", "ds_share_mean_renter"),
        "less effect on renters (owner-renter gap widens)",
    ),
    Expectation(
        "insurance_discount",
        "ds_share_mean_insured_owner",
        +1,
        _m("ds_share_mean_insured_owner"),
        "more mitigation by insured owners",
    ),
    Expectation("early_warning", "timely_share", +1, _m("timely_share"), "earlier departures"),
    Expectation("early_warning", "harm_proxy", -1, _m("harm_proxy"), "fewer agents trapped"),
    Expectation(
        "tourist_alerts",
        "timely_share_tourist",
        +1,
        _m("timely_share_tourist"),
        "tourists leave in time more often",
    ),
    Expectation(
        "tourist_alerts",
        "resident_minus_tourist_timely",
        -1,
        _gap("timely_share_residents", "timely_share_tourist"),
        "tourist response closes in on residents'",
    ),
    Expectation(
        "landlord_requirement",
        "ds_share_mean_renter",
        +1,
        _m("ds_share_mean_renter"),
        "closes the renter exposure gap",
    ),
]


def _run_one(args: tuple[str, int, list[str], list[str]]) -> tuple[str, int, dict[str, Any]]:
    policy, seed, files, overrides = args
    cfg = load_config(files, [*overrides, f"seed={seed}"])
    m = GYEModel(cfg)
    m.run()
    return policy, seed, m.recorder.summary()


def run_sanity(
    seeds: list[int],
    *,
    backend: str = "rules",
    extra_overrides: list[str] | None = None,
    experiment: Path | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    experiment = experiment or CONFIG_DIR / "experiments" / "policy_sanity.yaml"
    policies = ["baseline", *sorted({e.policy for e in EXPECTATIONS})]
    jobs = [
        (
            p,
            s,
            [str(experiment), str(CONFIG_DIR / "policies" / f"{p}.yaml")],
            [f"backend.name={backend}", *(extra_overrides or [])],
        )
        for p in policies
        for s in seeds
    ]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_run_one, jobs))
    by = {(p, s): summ for p, s, summ in results}

    rows = []
    for exp in EXPECTATIONS:
        diffs = []
        for s in seeds:
            a, b = exp.fn(by[(exp.policy, s)]), exp.fn(by[("baseline", s)])
            if a is not None and b is not None:
                diffs.append(a - b)
        d = np.asarray(diffs, float)
        mean = float(d.mean()) if d.size else float("nan")
        lo, hi = _bootstrap_ci(d)
        rows.append(
            {
                "policy": exp.policy,
                "metric": exp.metric,
                "expected": "up" if exp.direction > 0 else "down",
                "mean_diff": mean,
                "ci_lo": lo,
                "ci_hi": hi,
                "n_pairs": int(d.size),
                "share_right_sign": float((np.sign(d) == exp.direction).mean()) if d.size else 0.0,
                "pass": bool(d.size and mean * exp.direction > 0),
                "note": exp.note,
            }
        )
    return {"rows": rows, "summaries": by, "all_pass": all(r["pass"] for r in rows)}


def _bootstrap_ci(d: np.ndarray, n: int = 2000, alpha: float = 0.05) -> tuple[float, float]:
    if d.size < 2:
        return (float("nan"), float("nan"))
    g = np.random.default_rng(12345)
    means = d[g.integers(0, d.size, size=(n, d.size))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
