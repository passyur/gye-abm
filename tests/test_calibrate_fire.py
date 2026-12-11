"""Fire calibration: weather, the days used, one run, and the calibrated settings file."""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.calibrate_fire import (  # noqa: E402
    DOWNLOADS,
    MAPS,
    days,
    emc,
    fire_config,
    masks,
    run_day,
)
from gye_abm.config import FUEL_NAMES, FireConfig, load_config  # noqa: E402

have_maps = all(p.exists() for p in MAPS.values())
have_weather = (DOWNLOADS / "roosevelt/weather_days/PNA_20180921_1001.csv").exists()


def test_emc_follows_the_nfdrs_table() -> None:
    # Simard (1968): drier with lower humidity and higher temperature, about 2-3% on a hot dry day
    assert emc(10, 80) < emc(30, 80) < emc(60, 80)
    assert emc(30, 90) < emc(30, 50)
    assert 0.01 < emc(12, 72) < 0.04
    assert 0.12 < emc(80, 40) < 0.25


def test_fire_config_scales_every_fuel() -> None:
    base, cal = FireConfig(), fire_config((0.4, 0.25, 2))
    for n in FUEL_NAMES:
        assert cal.fuels[n].base_p == pytest.approx(base.fuels[n].base_p * 0.4)
    assert cal.wind_c2 == 0.25


def test_calibrated_file_loads_on_top_of_the_base() -> None:
    cfg = load_config([ROOT / "configs/fire/calibrated.yaml"])
    base = FireConfig()
    assert all(cfg.fire.fuels[n].base_p <= base.fuels[n].base_p for n in FUEL_NAMES)
    assert {w.spread_substeps for w in cfg.fire.weather_presets.values()} == {1}
    # only spread changes: weather presets keep their wind and moisture
    for k, w in cfg.fire.weather_presets.items():
        assert w.wind_speed_ms == base.weather_presets[k].wind_speed_ms


@pytest.mark.skipif(not have_maps, reason="no fire maps")
def test_days_follow_the_plan() -> None:
    r, t = days("roosevelt"), days("togwotee")
    assert [d.label for d in r] == ["Roosevelt, 23 Sep", "Roosevelt, 24 Sep", "Roosevelt, 25 Sep"]
    assert len(t) == 6 and t[-1].label == "Pack Trail, 5 Oct"
    for d in r + t:
        start, grew = masks(d)
        assert grew.sum() * 0.25 == d.observed_ha > 100
        assert not (start & grew).any()
        assert dt.timedelta(hours=12) < d.end_time - d.start_time < dt.timedelta(hours=28)


@pytest.mark.skipif(not (have_maps and have_weather), reason="no fire maps or weather")
def test_a_day_runs_the_same_twice_and_slower_spread_burns_less() -> None:
    d = days("roosevelt")[2]
    a, b = run_day(d, (0.3, 0.25, 1), 0), run_day(d, (0.3, 0.25, 1), 0)
    assert np.array_equal(a, b)
    assert run_day(d, (0.15, 0.25, 1), 0).sum() < a.sum() < run_day(d, (1.0, 0.25, 1), 0).sum()


# ---- second calibration (analysis/calibrate_fire2.py)

from analysis import calibrate_fire as c1  # noqa: E402
from analysis import calibrate_fire2 as c2  # noqa: E402


def test_second_grid_scales_spread_and_burn_time() -> None:
    base, cal = FireConfig(), c2.fire_config((2.0, 0.25, 0.15, 0.3, 16))
    for n in FUEL_NAMES:
        assert cal.fuels[n].base_p == pytest.approx(min(base.fuels[n].base_p * 2.0, 1.0))
        assert cal.fuels[n].burn_ticks == base.fuels[n].burn_ticks * 16
    assert (cal.wind_c2, cal.moisture_extinction, cal.spread_rate_per_ms) == (0.25, 0.15, 0.3)
    assert c2.settings_of(c2.FIRST, c2.FIRST) == ["first calibration", "second calibration"]


@pytest.mark.skipif(not (have_maps and have_weather), reason="no fire maps or weather")
def test_second_calibration_reproduces_the_first_at_its_settings() -> None:
    d = c1.days("roosevelt")[1]
    assert np.array_equal(c1.run_day(d, (0.4, 0.4, 1), 0), c2.run_day(d, c2.FIRST, 0))


@pytest.mark.skipif(not (have_maps and have_weather), reason="no fire maps or weather")
def test_longer_burning_keeps_a_night_start_alive() -> None:
    d = c1.days("roosevelt")[0]  # starts at 04:40
    short = c2.run_day(d, (0.3, 0.4, 0.2, 0.15, 1), 0).sum()
    long = c2.run_day(d, (0.3, 0.4, 0.2, 0.15, 16), 0).sum()
    assert long > 10 * short


@pytest.mark.skipif(not c2.CAL2.exists(), reason="second calibration not run")
def test_second_calibrated_file_loads() -> None:
    cfg = load_config([c2.CAL2])
    assert cfg.fire.spread_rate_per_ms is not None
    m = [cfg.fire.weather_presets[k].moisture for k in ("extreme", "dry", "normal")]
    assert m == sorted(m)
