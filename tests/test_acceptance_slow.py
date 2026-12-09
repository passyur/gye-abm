"""Milestone acceptance runs. Slow: `make test-slow`."""

from __future__ import annotations

import time

import pytest

from gye_abm.config import load_config
from gye_abm.metrics.sanity import run_sanity
from gye_abm.model import GYEModel


@pytest.mark.slow
def test_thirty_year_run_completes() -> None:
    cfg = load_config(overrides=["time.years=30", "weather=dry", "output.decision_log=none"])
    t0 = time.perf_counter()
    m = GYEModel(cfg)
    m.run()
    assert len(m.recorder.yearly) == 30
    s = m.recorder.summary()
    assert s["years"] == 30
    print(f"30-year run: {time.perf_counter() - t0:.1f}s, {s['n_events']} events")


@pytest.mark.slow
def test_every_policy_moves_outcomes_in_expected_direction_under_rules() -> None:
    res = run_sanity(list(range(4)), backend="rules")
    failed = [r for r in res["rows"] if not r["pass"]]
    assert not failed, failed
