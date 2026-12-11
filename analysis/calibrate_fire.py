# %% [markdown]
# # Calibrating fire spread against three real fires
#
# Plan: `analysis/plan_fire_calibration.md`, written before these runs.
#
#     uv run python fit/prepare_fires.py      # once, from the downloads
#     uv run python analysis/calibrate_fire.py
#
# Real fires, land and weather; the model's fire spread. No households.

# %%
from __future__ import annotations

import argparse
import csv
import datetime as dt
import itertools
import json
import math
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis._style import BLUE, GRAY, INK, ORANGE, clean, finish, setup
from gye_abm.config import FUEL_NAMES, FireConfig, WeatherPreset, load_config
from gye_abm.parallel import process_pool
from gye_abm.world.fire import BURNED, BURNING, CAFireModel

ROOT = Path(__file__).resolve().parents[1]
MAPS = {a: ROOT / f"configs/validation/fires_{a}.npz" for a in ("roosevelt", "togwotee")}
DOWNLOADS = ROOT / "cache" / "downloads"
TICK_MIN = 5
CROP = 80  # cells: 4 km of map around each day's outlines
KEEP = 2 / 3  # a day is used if this share of its growth is inside the map
P_SCALE = (0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0)
WIND_C2 = (0.131, 0.25, 0.4)
SUBSTEPS = (1, 2, 3)
SEARCH_SEEDS, TEST_SEEDS = 4, 16
CURRENT = [(1.0, 0.131, k) for k in SUBSTEPS]
Params = tuple[float, float, int]  # p_scale, wind_c2, substeps


# ---- weather


def emc(rh: float, temp_f: float) -> float:
    """Equilibrium moisture content of dead fine fuel, fraction (Simard 1968, as in NFDRS)."""
    h, t = rh, temp_f
    if h < 10:
        m = 0.03229 + 0.281073 * h - 0.000578 * h * t
    elif h < 50:
        m = 2.22749 + 0.160107 * h - 0.01478 * t
    else:
        m = 21.0606 + 0.005565 * h * h - 0.00035 * h * t - 0.483199 * h
    return max(m, 0.0) / 100


@cache
def hourly(area: str) -> dict[dt.datetime, tuple[float, float, float]]:
    """Local hour -> (wind m/s, direction the wind blows toward in degrees, dead fuel moisture)."""
    meta = json.loads(str(np.load(MAPS[area])["meta"]))
    obs: dict[dt.datetime, list[tuple[float, float, float, float]]] = {}
    for name in meta["weather"]:
        with open(DOWNLOADS / name) as f:
            for row in csv.DictReader(f):
                try:
                    kt, d = float(row["sknt"]), float(row["drct"])
                    rh, tf = float(row["relh"]), float(row["tmpf"])
                except ValueError:
                    continue
                t = dt.datetime.fromisoformat(row["valid"]).replace(minute=0)
                obs.setdefault(t, []).append((kt * 0.514444, d, rh, tf))
    out = {}
    for t, xs in sorted(obs.items()):
        s = np.array(xs)
        toward = np.radians(s[:, 1] + 180)
        e, n = (s[:, 0] * np.sin(toward)).mean(), (s[:, 0] * np.cos(toward)).mean()
        direction = math.degrees(math.atan2(e, n)) % 360
        moisture = emc(float(s[:, 2].mean()), float(s[:, 3].mean()))
        out[t] = (float(s[:, 0].mean()), direction, moisture)
    return out


def weather_at(area: str, t: dt.datetime) -> tuple[float, float, float]:
    """The hour's weather, or the nearest hour reported."""
    w = hourly(area)
    h = t.replace(minute=0, second=0)
    if h in w:
        return w[h]
    return w[min(w, key=lambda k: abs((k - h).total_seconds()))]


# ---- days


@dataclass(frozen=True)
class Day:
    area: str
    index: int
    label: str
    start_time: dt.datetime
    end_time: dt.datetime
    window: tuple[slice, slice]
    observed_ha: float

    @property
    def ticks(self) -> int:
        return round((self.end_time - self.start_time).total_seconds() / 60 / TICK_MIN)


@cache
def land(area: str) -> dict[str, np.ndarray]:
    z = np.load(MAPS[area])
    return {k: z[k] for k in z.files}


def masks(day: Day) -> tuple[np.ndarray, np.ndarray]:
    """(burned at the start, observed growth), cropped."""
    m = land(day.area)
    d = json.loads(str(m["meta"]))["days"][day.index]
    start = np.logical_or.reduce([m[f"o_{b}"] for b in d["before"]])
    grew = m[f"o_{d['end']}"] & ~start
    return start[day.window], grew[day.window]


def days(area: str) -> list[Day]:
    m = land(area)
    meta = json.loads(str(m["meta"]))
    out = []
    for i, d in enumerate(meta["days"]):
        whole = d["grew_ha_in_all"]
        if whole is not None and d["grew_ha_in_map"] < KEEP * whole:
            continue
        start = np.logical_or.reduce([m[f"o_{b}"] for b in d["before"]])
        grew = m[f"o_{d['end']}"] & ~start
        gr, gc = np.nonzero(grew)
        r0, r1 = max(gr.min() - CROP, 0), min(gr.max() + CROP + 1, grew.shape[0])
        c0, c1 = max(gc.min() - CROP, 0), min(gc.max() + CROP + 1, grew.shape[1])
        t0 = dt.datetime.fromisoformat(d["start_time"])
        t1 = dt.datetime.fromisoformat(d["end_time"])
        fire = "Roosevelt" if area == "roosevelt" else "Pack Trail" if i == 5 else "Fish Creek"
        out.append(
            Day(
                area,
                i,
                f"{fire}, {t1:%-d %b}",
                t0,
                t1,
                (slice(int(r0), int(r1)), slice(int(c0), int(c1))),
                float(grew.sum() * 0.25),
            )
        )
    return out


def edge(start: np.ndarray) -> np.ndarray:
    """Cells of the start next to unburned land, not on the crop's border."""
    e = start & ndimage.binary_dilation(~start, np.ones((3, 3), bool))
    e[0, :] = e[-1, :] = e[:, 0] = e[:, -1] = False
    return e


def sorensen(a: np.ndarray, b: np.ndarray) -> float:
    n = int(a.sum() + b.sum())
    return 2 * int((a & b).sum()) / n if n else float("nan")


def baseline(day: Day) -> np.ndarray:
    """Direction-blind: burnable cells nearest the start, as many as observed."""
    start, grew = masks(day)
    fuel = land(day.area)["fuel"][day.window]
    dist = ndimage.distance_transform_edt(~start)
    ok = (~start) & (fuel != FUEL_NAMES.index("nonburnable"))
    order = np.argsort(np.where(ok, dist, np.inf), axis=None, kind="stable")[: int(grew.sum())]
    out = np.zeros(start.shape, bool)
    out.flat[order] = True
    return out


# ---- the model on a day


def fire_config(p: Params) -> FireConfig:
    scale, c2, _ = p
    base = FireConfig()
    over = [f"fire.fuels.{n}.base_p={base.fuels[n].base_p * scale:.6g}" for n in FUEL_NAMES]
    return load_config(None, [*over, f"fire.wind_c2={c2}"]).fire


@cache
def _model(day: Day, scale: float, c2: float) -> tuple[CAFireModel, np.ndarray]:
    m, cfg = land(day.area), fire_config((scale, c2, 1))
    fuel = m["fuel"][day.window].copy()
    fuel[m["homes"][day.window] > 0] = FUEL_NAMES.index("developed")
    road = m["road"][day.window] > 0
    fuel[road] = FUEL_NAMES.index("grass")
    offs = np.array([cfg.fuels[n].moisture_offset for n in FUEL_NAMES], np.float32)
    return CAFireModel(fuel, m["elevation"][day.window], 50.0, cfg, road=road), offs[fuel]


def run_day(day: Day, p: Params, seed: int) -> np.ndarray:
    """Modeled growth at the day's end."""
    scale, c2, k = p
    model, moist = _model(day, scale, c2)
    start, _ = masks(day)

    def weather(t: dt.datetime) -> WeatherPreset:
        speed, toward, m = weather_at(day.area, t)
        return WeatherPreset(
            wind_speed_ms=speed, wind_dir_deg=toward, wind_dir_sd_deg=0.0, moisture=m,
            spot_mult=1.0, spread_substeps=k,
        )  # fmt: skip

    w = weather(day.start_time)
    rng = np.random.default_rng([len(day.area), day.index, seed])
    state = model.new_state(
        np.argwhere(edge(start)), model.receptivity(model.moisture_factor(moist, w)), w, rng,
        wind_dir_deg=w.wind_dir_deg,
    )  # fmt: skip
    state.status[start & (state.status != BURNING)] = BURNED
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
    return (state.status != 0) & ~start


def _job(args: tuple[Day, Params, int]) -> tuple[str, int, Params, int, float, float]:
    day, p, seed = args
    _, grew = masks(day)
    g = run_day(day, p, seed)
    return day.area, day.index, p, seed, float(g.sum() * 0.25), sorensen(g, grew)


def evaluate(ds: list[Day], params: list[Params], seeds: int) -> pl.DataFrame:
    """Per day and setting: median growth and median Sorensen over seeds."""
    jobs = [(d, p, s) for p in params for d in ds for s in range(seeds)]
    with process_pool() as ex:
        rows = list(ex.map(_job, jobs, chunksize=4))
    df = pl.DataFrame(
        [
            {
                "area": a,
                "day": i,
                "p_scale": p[0],
                "wind_c2": p[1],
                "substeps": p[2],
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
        df.group_by(["area", "day", "p_scale", "wind_c2", "substeps"])
        .agg(
            pl.col("grown_ha").median(),
            pl.col("grown_ha").quantile(0.1).alias("grown_lo"),
            pl.col("grown_ha").quantile(0.9).alias("grown_hi"),
            pl.col("sorensen").median(),
        )
        .join(obs, on=["area", "day"])
        .with_columns(
            ((pl.col("grown_ha").clip(lower_bound=0.125) / pl.col("observed_ha")).log()).alias(
                "log_ratio"
            )
        )
        .sort(["p_scale", "wind_c2", "substeps", "area", "day"])
    )


def loss(per_day: pl.DataFrame) -> pl.DataFrame:
    """Mean squared log ratio of growth plus (1 - mean Sorensen), per setting."""
    return (
        per_day.group_by(["p_scale", "wind_c2", "substeps"])
        .agg(
            (pl.col("log_ratio") ** 2).mean().alias("far"),
            (1 - pl.col("sorensen").mean()).alias("where"),
            pl.col("log_ratio").abs().median().exp().alias("typical_factor"),
        )
        .with_columns((pl.col("far") + pl.col("where")).alias("loss"))
        .sort(["loss", "p_scale", "wind_c2", "substeps"])
    )


def best(per_day: pl.DataFrame) -> Params:
    r = loss(per_day).row(0, named=True)
    return float(r["p_scale"]), float(r["wind_c2"]), int(r["substeps"])


# ---- output


def calibrated_yaml(p: Params, path: Path) -> None:
    scale, c2, k = p
    base = FireConfig()
    doc = {
        "fire": {
            "fuels": {
                n: {"base_p": round(base.fuels[n].base_p * scale, 4)}
                for n in FUEL_NAMES
                if n != "nonburnable"
            },
            "wind_c2": c2,
            "weather_presets": {n: {"spread_substeps": k} for n in base.weather_presets},
        }
    }
    head = (
        "# Fire spread calibrated on nine days of three real fires (analysis/calibrate_fire.py,\n"
        "# plan: analysis/plan_fire_calibration.md). Generated; do not edit by hand.\n"
        f"# p_scale {scale}, wind_c2 {c2}, spread_substeps {k}. Layer it on top of the base:\n"
        "#   -c configs/fire/calibrated.yaml\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(head + yaml.safe_dump(doc, sort_keys=True))


def figure(tests: pl.DataFrame, base: pl.DataFrame, path: Path) -> None:
    """Out-of-sample growth per day: current settings against calibrated."""
    f, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
    cal = tests.filter(pl.col("setting") == "calibrated").sort(["area", "day"])
    labels = cal["label"].to_list()
    y = np.arange(len(labels))[::-1]
    for setting, color, dy in (("current, substeps 1", GRAY, 0.18), ("calibrated", BLUE, -0.18)):
        t = tests.filter(pl.col("setting") == setting).sort(["area", "day"])
        r = t["grown_ha"] / t["observed_ha"]
        lo, hi = t["grown_lo"] / t["observed_ha"], t["grown_hi"] / t["observed_ha"]
        a.hlines(y + dy, lo.clip(0.01), hi, color=color, lw=2)
        a.scatter(r.clip(0.01), y + dy, color=color, s=30, zorder=3, label=setting.capitalize())
    a.axvline(1, color=INK, lw=0.8)
    a.axvspan(0.5, 2, color=GRAY, alpha=0.12, lw=0)
    a.set_xscale("log")
    a.set_yticks(y, labels)
    a.set_xlabel("Modeled growth / observed growth (log scale; shaded: within a factor of 2)")
    a.set_title("How far, on days the calibration did not see", loc="left", color=INK)
    a.legend(frameon=False, loc="center left", fontsize=8)
    clean(a, "x")
    t = tests.filter(pl.col("setting") == "calibrated").sort(["area", "day"])
    c = tests.filter(pl.col("setting") == "current, substeps 1").sort(["area", "day"])
    bl = base.sort(["area", "day"])
    for vals, color, name, dy in (
        (c["sorensen"], GRAY, "Current", 0.22),
        (t["sorensen"], BLUE, "Calibrated", 0.0),
        (bl["sorensen"], ORANGE, "Direction-blind", -0.22),
    ):
        b.barh(y + dy, vals, height=0.2, color=color, label=name)
    b.set_yticks(y, [""] * len(y))
    b.set_xlim(0, 1)
    b.set_xlabel("Sorensen overlap with observed growth")
    b.set_title("Where", loc="left", color=INK)
    b.legend(frameon=False, loc="lower right", fontsize=8)
    clean(b, "x")
    finish(
        f,
        path,
        "Fire spread before and after calibration, tested on days it was not fitted to",
        "Fold A fits on Roosevelt and tests on Fish Creek and Pack Trail; fold B the reverse. "
        "16 runs per day, median and 10th-90th percentile.\nReal fires, land and airport "
        "weather (GeoMAC/WFIGS, LANDFIRE, USGS, Census, Microsoft, IEM); the model's fire, no "
        "firefighting.",
        head=0.32,
    )


def main(out: Path) -> None:
    setup()
    out.mkdir(parents=True, exist_ok=True)
    r_days, t_days = days("roosevelt"), days("togwotee")
    grid = list(itertools.product(P_SCALE, WIND_C2, SUBSTEPS))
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
        ev = evaluate(test_days, [p, *CURRENT], TEST_SEEDS)
        for row in ev.iter_rows(named=True):
            q = (row["p_scale"], row["wind_c2"], row["substeps"])
            setting = "calibrated" if q == p else f"current, substeps {q[2]}"
            tests.append({"fold": name, "setting": setting, **row})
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
    (out / "picks.json").write_text(json.dumps(picks, indent=2) + "\n")
    calibrated_yaml(picks["C"], ROOT / "configs/fire/calibrated.yaml")
    figure(test, base, out / "calibration.png")
    with pl.Config(tbl_rows=60, tbl_width_chars=200, float_precision=3):
        print(picks)
        for name in ("A", "B", "C"):
            print(pl.read_csv(out / f"loss_{name}.csv"))
        print(test.select(["fold", "setting", "label", "observed_ha", "grown_ha", "sorensen"]))
        print(base)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "analysis/figures/fire_calibration")
    main(ap.parse_args().out)
