# %% [markdown]
# # Calibrating fire spread again, with spread that answers to wind and dryness
#
# Plan: `analysis/plan_fire_calibration2.md`, written before these runs. Same days, weather and
# scoring as `analysis/calibrate_fire.py`; adds wind-driven speed and calibrates moisture of
# extinction.
#
#     uv run python analysis/calibrate_fire2.py
#
# Real fires, land and weather; the model's fire spread. No households.

# %%
from __future__ import annotations

import argparse
import copy
import datetime as dt
import itertools
import json
import math
import sys
from functools import cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis._style import AQUA, BLUE, GRAY, INK, ORANGE, clean, finish, setup
from analysis.calibrate_fire import (
    TICK_MIN,
    Day,
    baseline,
    days,
    edge,
    hourly,
    land,
    masks,
    sorensen,
    weather_at,
)
from gye_abm.config import FUEL_NAMES, FireConfig, WeatherPreset, load_config
from gye_abm.parallel import process_pool
from gye_abm.world.fire import BURNING, UNBURNED, CAFireModel

ROOT = Path(__file__).resolve().parents[1]
P_SCALE = (0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 1.0)
WIND_C2 = (0.131, 0.25, 0.4)
EXTINCTION = (0.30, 0.20, 0.15, 0.12)
RATE = (0.0, 0.15, 0.3, 0.5)
BURN = (1, 4, 16, 48)
SEARCH_SEEDS, TEST_SEEDS = 4, 16
Params = tuple[float, float, float, float, int]  # p_scale, wind_c2, extinction, rate, burn
KEYS = ["p_scale", "wind_c2", "extinction", "rate", "burn"]
GRID: dict[str, tuple[float, ...]] = {
    "p_scale": P_SCALE,
    "wind_c2": WIND_C2,
    "extinction": EXTINCTION,
    "rate": RATE,
    "burn": BURN,
}
# the current settings with one step per tick, and the first calibration, in these terms
CURRENT: Params = (1.0, 0.131, 0.30, 0.0, 1)
FIRST: Params = (0.4, 0.4, 0.30, 0.0, 1)
CAL2 = ROOT / "configs/fire/calibrated2.yaml"
IGNITIONS = 64
QUANTILES = {"extreme": 0.10, "dry": 0.25, "normal": 0.50}


def fire_config(p: Params) -> FireConfig:
    scale, c2, mx, rate, burn = p
    base = FireConfig()
    over = [f"fire.fuels.{n}.burn_ticks={base.fuels[n].burn_ticks * burn}" for n in FUEL_NAMES]
    over += [
        f"fire.fuels.{n}.base_p={min(base.fuels[n].base_p * scale, 1.0):.6g}" for n in FUEL_NAMES
    ]
    over += [
        f"fire.wind_c2={c2}",
        f"fire.moisture_extinction={mx}",
        f"fire.spread_rate_per_ms={rate}",
    ]
    return load_config(None, over).fire


@cache
def _base_model(day: Day) -> tuple[CAFireModel, np.ndarray, np.ndarray]:
    """The day's model at base settings (slopes are the slow part), its fuels and road cells."""
    m, cfg = land(day.area), FireConfig()
    fuel = m["fuel"][day.window].copy()
    fuel[m["homes"][day.window] > 0] = FUEL_NAMES.index("developed")
    road = m["road"][day.window] > 0
    fuel[road] = FUEL_NAMES.index("grass")
    return CAFireModel(fuel, m["elevation"][day.window], 50.0, cfg, road=road), fuel, road


def _model(day: Day, p: Params) -> tuple[CAFireModel, np.ndarray]:
    """The day's model with setting p, sharing slopes with the base model."""
    base, fuel, road = _base_model(day)
    cfg = fire_config(p)
    model = copy.copy(base)
    model.cfg = cfg
    bp = np.array([cfg.fuels[n].base_p for n in FUEL_NAMES], np.float32)[fuel]
    model.base_p = np.where(road, bp * cfg.road_factor, bp).astype(np.float32)
    model.burn_ticks = np.array([cfg.fuels[n].burn_ticks for n in FUEL_NAMES], np.int16)[fuel]
    offs = np.array([cfg.fuels[n].moisture_offset for n in FUEL_NAMES], np.float32)
    return model, offs[fuel]


def run_day(day: Day, p: Params, seed: int) -> np.ndarray:
    """Modeled growth at the day's end."""
    model, moist = _model(day, p)
    start, _ = masks(day)

    def weather(t: dt.datetime) -> WeatherPreset:
        speed, toward, m = weather_at(day.area, t)
        return WeatherPreset(
            wind_speed_ms=speed, wind_dir_deg=toward, wind_dir_sd_deg=0.0, moisture=m, spot_mult=1.0
        )

    w = weather(day.start_time)
    rng = np.random.default_rng([len(day.area), day.index, seed])
    recept = model.receptivity(model.moisture_factor(moist, w))
    state = model.new_state(np.argwhere(edge(start)), recept, w, rng, wind_dir_deg=w.wind_dir_deg)
    state.status[start & (state.status != BURNING)] = 2
    hour = day.start_time.replace(minute=0)
    for t in range(day.ticks):
        now = day.start_time + dt.timedelta(minutes=TICK_MIN * t)
        if now.replace(minute=0) != hour:
            hour = now.replace(minute=0)
            w = weather(now)
            state.wind_speed, state.wind_dir_deg = w.wind_speed_ms, w.wind_dir_deg
            state.receptivity = model.receptivity(model.moisture_factor(moist, w))
        if not state.active:
            break
        model.step(state)
    return (state.status != UNBURNED) & ~start


def _job(args: tuple[Day, Params, int]) -> tuple[str, int, Params, int, float, float]:
    day, p, seed = args
    _, grew = masks(day)
    g = run_day(day, p, seed)
    return day.area, day.index, p, seed, float(g.sum() * 0.25), sorensen(g, grew)


def evaluate(ds: list[Day], params: list[Params], seeds: int) -> pl.DataFrame:
    """Per day and setting: median growth (10th-90th percentile) and median Sorensen over seeds."""
    jobs = [(d, p, s) for d in ds for p in params for s in range(seeds)]
    with process_pool() as ex:
        rows = list(ex.map(_job, jobs, chunksize=16))
    df = pl.DataFrame(
        [
            {
                "area": a,
                "day": i,
                **dict(zip(KEYS, p, strict=True)),
                "seed": s,
                "grown_ha": g,
                "sorensen": sr,
            }
            for a, i, p, s, g, sr in rows
        ]
    )
    obs = pl.DataFrame(
        [
            {"area": d.area, "day": d.index, "label": d.label, "observed_ha": d.observed_ha}
            for d in ds
        ]
    )
    return (
        df.group_by(["area", "day", *KEYS])
        .agg(
            pl.col("grown_ha").median(),
            pl.col("grown_ha").quantile(0.1).alias("grown_lo"),
            pl.col("grown_ha").quantile(0.9).alias("grown_hi"),
            pl.col("sorensen").median(),
        )
        .join(obs, on=["area", "day"])
        .with_columns(
            (pl.col("grown_ha").clip(lower_bound=0.125) / pl.col("observed_ha"))
            .log()
            .alias("log_ratio")
        )
        .sort([*KEYS, "area", "day"])
    )


def loss(per_day: pl.DataFrame) -> pl.DataFrame:
    """Mean squared log ratio of growth plus (1 - mean Sorensen), per setting."""
    return (
        per_day.group_by(KEYS)
        .agg(
            (pl.col("log_ratio") ** 2).mean().alias("far"),
            (1 - pl.col("sorensen").mean()).alias("where"),
            pl.col("log_ratio").abs().median().exp().alias("typical_factor"),
        )
        .with_columns((pl.col("far") + pl.col("where")).alias("loss"))
        .sort(["loss", *KEYS])
    )


def best(per_day: pl.DataFrame) -> Params:
    r = loss(per_day).row(0, named=True)
    return (
        float(r["p_scale"]),
        float(r["wind_c2"]),
        float(r["extinction"]),
        float(r["rate"]),
        int(r["burn"]),
    )


def settings_of(q: Params, pick: Params) -> list[str]:
    """Names of the compared settings equal to q (the pick may equal an earlier setting)."""
    named = (("current", CURRENT), ("first calibration", FIRST), ("second calibration", pick))
    return [s for s, p in named if p == q]


def big_and_slow(search: pl.DataFrame) -> dict[str, float | int]:
    """Can any setting fit Roosevelt's slow days and its big run? Added after the search (plan:
    Deviations)."""
    w = search.with_columns((pl.col("grown_ha") / pl.col("observed_ha")).alias("r")).pivot(
        on="label", index=KEYS, values="r"
    )
    slow = w.filter(
        pl.col("Roosevelt, 24 Sep").is_between(0.5, 2),
        pl.col("Roosevelt, 25 Sep").is_between(0.5, 2),
    )
    togwotee = [c for c in w.columns if c.startswith(("Fish", "Pack"))]
    model = (w["Roosevelt, 23 Sep"] / w["Roosevelt, 24 Sep"]).to_numpy()  # relative to observed
    best23 = float(np.max(slow["Roosevelt, 23 Sep"].to_numpy()))
    return {
        "settings": w.height,
        "with 24 and 25 Sep within 2x": slow.height,
        "best 23 Sep ratio among those": round(best23, 3),
        "observed 23 Sep growth / 24 Sep": round(3202.75 / 461.0, 2),
        "median modeled 23/24 growth, relative to observed": round(float(np.median(model)), 3),
        "with all six Togwotee days within 2x": w.filter(
            pl.all_horizontal([pl.col(c).is_between(0.5, 2) for c in togwotee])
        ).height,
    }


# ---- settings for the full model


def preset_moisture(ds: list[Day]) -> dict[str, float]:
    """Quantiles of hourly fuel moisture over the days' hours (plan: full-model settings)."""
    xs = [
        m
        for d in ds
        for t, (_, _, m) in hourly(d.area).items()
        if d.start_time.replace(minute=0) <= t <= d.end_time
    ]
    return {k: round(float(np.quantile(xs, q)), 4) for k, q in QUANTILES.items()}


def calibrated_yaml(p: Params, moisture: dict[str, float], path: Path) -> None:
    scale, c2, mx, rate, burn = p
    base = FireConfig()
    doc = {
        "fire": {
            "fuels": {
                n: {
                    "base_p": round(min(base.fuels[n].base_p * scale, 1.0), 4),
                    "burn_ticks": base.fuels[n].burn_ticks * burn,
                }
                for n in FUEL_NAMES
                if n != "nonburnable"
            },
            "wind_c2": c2,
            "moisture_extinction": mx,
            "spread_rate_per_ms": rate,
            "weather_presets": {n: {"moisture": moisture[n]} for n in base.weather_presets},
        }
    }
    head = (
        "# Fire spread calibrated again on nine days of three real fires, with speed that rises\n"
        "# with wind (analysis/calibrate_fire2.py, plan: analysis/plan_fire_calibration2.md).\n"
        "# Generated; do not edit by hand. Preset moisture: quantiles of the hourly moisture.\n"
        f"# p_scale {scale}, wind_c2 {c2}, moisture_extinction {mx}, spread_rate_per_ms {rate},\n"
        f"# burn_ticks x{burn}.\n"
        "#   -c configs/fire/calibrated2.yaml\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(head + yaml.safe_dump(doc, sort_keys=True))


def _ignite(args: tuple[str, str, int]) -> tuple[str, str, int, float]:
    area, preset, i = args
    cfg = load_config([CAL2])
    m = land(area)
    fuel = m["fuel"].copy()
    fuel[m["homes"] > 0] = FUEL_NAMES.index("developed")
    road = m["road"] > 0
    fuel[road] = FUEL_NAMES.index("grass")
    model = CAFireModel(fuel, m["elevation"], 50.0, cfg.fire, road=road)
    offs = np.array([cfg.fire.fuels[n].moisture_offset for n in FUEL_NAMES], np.float32)[fuel]
    w = cfg.fire.weather_presets[preset]
    ok = np.argwhere(fuel != FUEL_NAMES.index("nonburnable"))
    rng = np.random.default_rng([7, len(area), i])
    cell = ok[rng.integers(len(ok))]
    state = model.new_state(cell[None], model.receptivity(model.moisture_factor(offs, w)), w, rng)
    for _ in range(cfg.event.max_ticks):
        if not state.active:
            break
        model.step(state)
    return area, preset, i, float((state.status != UNBURNED).sum() * 0.25)


def single_ignitions() -> pl.DataFrame:
    jobs = [
        (a, k, i) for a in ("roosevelt", "togwotee") for k in QUANTILES for i in range(IGNITIONS)
    ]
    with process_pool() as ex:
        rows = list(ex.map(_ignite, jobs, chunksize=4))
    df = pl.DataFrame(rows, schema=["area", "preset", "i", "ha"], orient="row")
    return (
        df.group_by(["area", "preset"])
        .agg(
            (pl.col("ha") > 1).mean().alias("share_past_1_ha"),
            pl.col("ha").median().alias("median_ha"),
            pl.col("ha").quantile(0.9).alias("p90_ha"),
        )
        .sort(["area", "preset"])
    )


# ---- criteria and figure


def criteria(
    tests: pl.DataFrame, base: pl.DataFrame, picks: dict[str, Params]
) -> dict[str, object]:
    """The plan's four tests, each with its value and whether it is met."""
    cal = tests.filter(pl.col("setting") == "second calibration")
    typical: dict[str, float] = {}
    where: dict[str, tuple[float, float]] = {}
    for f in ("A", "B"):
        t = cal.filter(pl.col("fold") == f)
        bl = base.join(t.select(["area", "day"]), on=["area", "day"])
        typical[f] = round(math.exp(float(np.median(np.abs(t["log_ratio"].to_numpy())))), 2)
        where[f] = (
            round(float(np.mean(t["sorensen"].to_numpy())), 3),
            round(float(np.mean(bl["sorensen"].to_numpy())), 3),
        )
    big = cal.filter((pl.col("fold") == "B") & (pl.col("label") == "Roosevelt, 23 Sep"))
    ratio = round(math.exp(float(big["log_ratio"].to_numpy()[0])), 3)
    steps = {
        k: abs(GRID[k].index(picks["A"][i]) - GRID[k].index(picks["B"][i]))
        for i, k in enumerate(KEYS)
    }
    return {
        "1 typical day factor by fold": typical,
        "2 Roosevelt 23 Sep ratio, fold B": ratio,
        "3 Sorensen: calibrated, direction-blind, by fold": where,
        "4 grid steps between fold picks": steps,
        "met": {
            "1": all(v <= 2 for v in typical.values()),
            "2": 1 / 3 <= ratio <= 3,
            "3": all(a > b for a, b in where.values()),
            "4": max(steps.values()) <= 1,
        },
    }


def figure(tests: pl.DataFrame, base: pl.DataFrame, path: Path) -> None:
    f, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    cal = tests.filter(pl.col("setting") == "second calibration").sort(["area", "day"])
    labels = cal["label"].to_list()
    y = np.arange(len(labels))[::-1]
    styles = (
        ("current", GRAY, 0.24, "Current"),
        ("first calibration", AQUA, 0.0, "First calibration"),
        ("second calibration", BLUE, -0.24, "Second calibration"),
    )
    for setting, color, dy, name in styles:
        t = tests.filter(pl.col("setting") == setting).sort(["area", "day"])
        r = t["grown_ha"] / t["observed_ha"]
        lo, hi = t["grown_lo"] / t["observed_ha"], t["grown_hi"] / t["observed_ha"]
        a.hlines(y + dy, lo.clip(0.01), hi, color=color, lw=2)
        a.scatter(r.clip(0.01), y + dy, color=color, s=28, zorder=3, label=name)
    a.axvline(1, color=INK, lw=0.8)
    a.axvspan(0.5, 2, color=GRAY, alpha=0.12, lw=0)
    a.set_xscale("log")
    a.set_yticks(y, labels)
    a.set_xlabel("Modeled growth / observed growth (log scale; shaded: within a factor of 2)")
    a.set_title("How far (second calibration: days it did not see)", loc="left", color=INK)
    a.legend(frameon=False, loc="center left", fontsize=8)
    clean(a, "x")
    bl = base.sort(["area", "day"])
    bars = [*[(s, c, n) for s, c, _, n in styles], ("blind", ORANGE, "Direction-blind")]
    for j, (setting, color, name) in enumerate(bars):
        vals = (
            bl["sorensen"]
            if setting == "blind"
            else tests.filter(pl.col("setting") == setting).sort(["area", "day"])["sorensen"]
        )
        b.barh(y + 0.3 - 0.2 * j, vals, height=0.18, color=color, label=name)
    b.set_yticks(y, [""] * len(y))
    b.set_xlim(0, 1)
    b.set_xlabel("Sorensen overlap with observed growth")
    b.set_title("Where", loc="left", color=INK)
    b.legend(frameon=False, loc="lower right", fontsize=8)
    clean(b, "x")
    finish(
        f,
        path,
        "Fire spread calibrated again with burn time, dryness and wind-driven speed as options",
        "Second calibration: fold A fits on Roosevelt and tests on Fish Creek and Pack Trail; "
        "fold B the reverse. The first calibration's settings\nwere fitted on all nine days, so "
        "they are not out of sample here. 16 runs per day, median and 10th-90th percentile.\n"
        "Real fires, land and airport weather (GeoMAC/WFIGS, LANDFIRE, USGS, Census, Microsoft, "
        "IEM); the model's fire, no firefighting.",
        head=0.36,
    )


def main(out: Path) -> None:
    setup()
    out.mkdir(parents=True, exist_ok=True)
    r_days, t_days = days("roosevelt"), days("togwotee")
    grid = list(itertools.product(P_SCALE, WIND_C2, EXTINCTION, RATE, BURN))
    search = evaluate(r_days + t_days, grid, SEARCH_SEEDS)
    search.write_csv(out / "search.csv", float_precision=4)
    folds = {
        "A": (search.filter(pl.col("area") == "roosevelt"), t_days),
        "B": (search.filter(pl.col("area") == "togwotee"), r_days),
    }
    tests, picks = [], {}
    for name, (fit, test_days) in folds.items():
        p = best(fit)
        picks[name] = p
        ev = evaluate(test_days, list(dict.fromkeys([p, FIRST, CURRENT])), TEST_SEEDS)
        for row in ev.iter_rows(named=True):
            q = (row["p_scale"], row["wind_c2"], row["extinction"], row["rate"], row["burn"])
            for s in settings_of(q, p):
                tests.append({"fold": name, "setting": s, **row})
    picks["C"] = best(search)
    test = pl.DataFrame(tests)
    test.write_csv(out / "tests.csv", float_precision=4)
    base = pl.DataFrame(
        [
            {
                "area": d.area,
                "day": d.index,
                "label": d.label,
                "sorensen": sorensen(baseline(d), masks(d)[1]),
            }
            for d in r_days + t_days
        ]
    )
    base.write_csv(out / "baseline.csv", float_precision=4)
    for name, fit in (("A", folds["A"][0]), ("B", folds["B"][0]), ("C", search)):
        loss(fit).head(5).with_columns(pl.lit(name).alias("fold")).write_csv(
            out / f"loss_{name}.csv", float_precision=4
        )
    crit = criteria(test, base, picks)
    moisture = preset_moisture(r_days + t_days)
    (out / "picks.json").write_text(
        json.dumps({"picks": picks, "criteria": crit, "preset_moisture": moisture}, indent=2) + "\n"
    )
    calibrated_yaml(picks["C"], moisture, CAL2)
    (out / "big_and_slow.json").write_text(json.dumps(big_and_slow(search), indent=2) + "\n")
    ign = single_ignitions()
    ign.write_csv(out / "single_ignitions.csv", float_precision=3)
    figure(test, base, out / "calibration2.png")
    with pl.Config(tbl_rows=80, tbl_width_chars=200, float_precision=3):
        print(json.dumps({"picks": picks, "criteria": crit, "moisture": moisture}, indent=1))
        for name in ("A", "B", "C"):
            print(pl.read_csv(out / f"loss_{name}.csv"))
        print(test.select(["fold", "setting", "label", "observed_ha", "grown_ha", "sorensen"]))
        print(ign)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "analysis/figures/fire_calibration2")
    main(ap.parse_args().out)
