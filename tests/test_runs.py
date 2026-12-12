"""Run events: an established fire making a big push, opt-in by weather preset."""

from __future__ import annotations

from typing import Any

import numpy as np

from gye_abm.config import FireConfig, load_config
from gye_abm.model import GYEModel
from gye_abm.world.fire import BURNED, BURNING, UNBURNED, FireState, run_config, start_patch
from tests.conftest import small_config

ONE = ["weather=dry", "event.ignitions_per_season=1", "time.years=3"]


def _events(*over: str) -> list[dict[str, Any]]:
    m = GYEModel(small_config(*ONE, *over))
    m.run()
    return list(m.recorder.events)


def test_run_settings_apply_to_spread() -> None:
    cfg = load_config(
        None,
        [
            "fire.run.p_scale=2.0",
            "fire.run.burn_scale=4",
            "fire.run.wind_c2=0.3",
            "fire.run.spread_rate_per_ms=0.2",
        ],
    )
    r, base = run_config(cfg.fire), FireConfig()
    assert r.fuels["grass"].base_p == min(base.fuels["grass"].base_p * 2, 1.0)
    assert r.fuels["lodgepole"].burn_ticks == base.fuels["lodgepole"].burn_ticks * 4
    assert (r.wind_c2, r.spread_rate_per_ms) == (0.3, 0.2)
    assert r.moisture_extinction == base.moisture_extinction


def test_start_patch_is_burned_inside_and_burning_on_the_rim() -> None:
    n = 41
    st = FireState(
        status=np.zeros((n, n), np.int8),
        burn_left=np.zeros((n, n), np.int16),
        ignited_at=np.full((n, n), -1, np.int32),
        receptivity=np.full((n, n), 0.3, np.float32),
        wind_speed=5.0,
        wind_dir_deg=0.0,
        spot_mult=1.0,
        rng=np.random.default_rng(0),
    )
    cells = start_patch(st, (20, 20), 6, np.full((n, n), 3, np.int16))
    assert st.status[20, 20] == BURNED and st.status[20, 26] == BURNING
    assert st.status[20, 28] == UNBURNED
    assert cells == int((st.status != UNBURNED).sum())
    assert 100 < cells < 130  # about pi x 6^2
    assert (st.burn_left[st.status == BURNING] == 3).all()


def test_no_runs_by_default_and_every_event_a_run_at_probability_one() -> None:
    base = _events()
    assert all(e["run_start_cells"] == 0 for e in base)
    runs = _events("event.run_probability={dry: 1.0}", "event.run_start_radius_cells=4")
    assert all(int(e["run_start_cells"]) > 0 for e in runs)
    # the run draw has its own stream: same ignitions and winds
    for a, b in zip(base, runs, strict=True):
        assert (a["ignition_r"], a["ignition_c"], a["wind_dir_deg"]) == (
            b["ignition_r"],
            b["ignition_c"],
            b["wind_dir_deg"],
        )


def test_runs_only_in_their_preset_and_burn_more() -> None:
    other = _events("event.run_probability={extreme: 1.0}")
    assert all(e["run_start_cells"] == 0 for e in other)
    fast = _events(
        "event.run_probability={dry: 1.0}",
        "event.run_start_radius_cells=4",
        "fire.run.burn_scale=4",
    )
    assert sum(int(e["cells_burned"]) for e in fast) > sum(int(e["cells_burned"]) for e in other)


def test_people_near_the_established_fire_have_left_before_a_run() -> None:
    base = _events()
    assert all(e["run_cleared"] == 0 for e in base)
    runs = _events("event.run_probability={dry: 1.0}", "event.run_start_radius_cells=4")
    everyone = _events(
        "event.run_probability={dry: 1.0}",
        "event.run_start_radius_cells=4",
        "event.run_cleared_cells=100000",
    )
    assert sum(int(e["run_cleared"]) for e in everyone) > sum(int(e["run_cleared"]) for e in runs)
    caught = [k for k in everyone[0] if k.startswith("caught_")]
    assert caught and all(int(e[k]) == 0 for e in everyone for k in caught)
