# %% [markdown]
# # Rare blow-up fires, sized from regional fire history
#
# Plan: `analysis/plan_blowups.md` (locked before this ran; see its Deviations for what the
# events-only FIRED file changed). Fits how often a fire event is a run, how big its established
# fire is, and the spread settings during a run, then runs the plan's four tests.
#
#     make fire-history                      # FIRED, FPA-FOD and MTBS cut to the box
#     uv run python analysis/fit_runs.py     # -> configs/fire/runs_fitted.yaml, figures/fit_runs/
#
# Real fire records and land; the model's fire spread. No households.

# %%
from __future__ import annotations

import argparse
import copy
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

from analysis._style import BLUE, GRAY, INK, ORANGE, clean, finish, setup
from analysis.calibrate_fire import baseline, days, land, masks, sorensen
from analysis.calibrate_fire2 import run_day
from gye_abm.config import FUEL_NAMES, FireConfig, load_config
from gye_abm.parallel import process_pool
from gye_abm.world.fire import UNBURNED, CAFireModel, run_config, start_patch

ROOT = Path(__file__).resolve().parents[1]
HIST = ROOT / "configs/validation"
CAL2 = ROOT / "configs/fire/calibrated2.yaml"
OUT_YAML = ROOT / "configs/fire/runs_fitted.yaml"
FIT, HOLD = (2001, 2014), (2015, 2022)  # FIRED ignition years; the hold-out ends January 2022
RUN_SHARE = 0.05  # a run day is in the top 5% of fire-days
DETECT_HA = 25.0  # FIRED's detection size, for the planned product of shares
CELL_HA = 0.25  # 50 m cells
ARENA, MARGIN = "togwotee", 200  # cells kept clear of the map edge
DRAWS, TEST_DRAWS = 16, 64
START_QUANTILES = 20  # A0 is drawn from this many quantiles of the fit fires' estimate
MIN_START_HA = 1.0
GRID: dict[str, tuple[float, ...]] = {
    "p_scale": (1.0, 2.0, 3.0, 5.0, 10.0),  # relative to calibrated2
    "wind_c2": (0.131, 0.25, 0.4),
    "extinction": (0.30, 0.20, 0.15),
    "rate": (0.0, 0.15, 0.3, 0.5),
    "burn": (1, 4),
}
KEYS = list(GRID)
Params = tuple[float, float, float, float, int]
WEATHER_SPLIT = {"dry": 0.5, "extreme": 1.5}  # x q; the Jackson runs use both equally
SENSITIVITY = {"fitted": 1.0, "half": 0.5, "double": 2.0}


# ---- the record


def fired() -> pl.DataFrame:
    """FIRED fires in the box, with rebuilt growth days and estimated size before the run."""
    d = pl.read_csv(HIST / "fire_history_fired.csv")
    return d.with_columns(
        (pl.col("area_ha") / pl.col("mean_day_ha")).round().clip(lower_bound=1).alias("n_days"),
        pl.when(pl.col("event_dur") > 1)
        .then(
            (pl.col("area_ha") - pl.col("max_day_ha"))
            * pl.col("days_to_max")
            / (pl.col("event_dur") - 1)
        )
        .otherwise(0.0)
        .alias("a0_ha"),
    )


def fire_days(d: pl.DataFrame) -> np.ndarray:
    """Each fire's biggest day, and its other growth days at their mean (plan: Deviations 1)."""
    out: list[float] = []
    for mx, area, n in d.select("max_day_ha", "area_ha", "n_days").iter_rows():
        k = int(n)
        out.append(mx)
        if k > 1:
            out += [(area - mx) / (k - 1)] * (k - 1)
    return np.array(out)


def record() -> dict[str, object]:
    """Run threshold, q, run-day sizes and starting sizes from the three sources."""
    d = fired()
    fit = d.filter(pl.col("year").is_between(*FIT))
    hold = d.filter(pl.col("year").is_between(*HOLD))
    threshold = float(np.quantile(fire_days(fit), 1 - RUN_SHARE))
    runs = {
        k: s.filter(pl.col("max_day_ha") >= threshold) for k, s in (("fit", fit), ("hold", hold))
    }
    fod = pl.read_csv(HIST / "fire_history_fpa_fod.csv", infer_schema_length=None)
    fod_fit = fod.filter(pl.col("FIRE_YEAR").is_between(*FIT))
    years = FIT[1] - FIT[0] + 1
    q_rate = (runs["fit"].height / years) / (fod_fit.height / years)
    q_product = (runs["fit"].height / fit.height) * float(
        np.mean(fod_fit["fire_size_ha"].to_numpy() >= DETECT_HA)
    )
    a0 = runs["fit"]["a0_ha"].to_numpy()
    qs = (np.arange(START_QUANTILES) + 0.5) / START_QUANTILES
    starts = [round(max(float(x), MIN_START_HA), 1) for x in np.quantile(a0, qs)]
    return {
        "threshold_ha": round(threshold, 1),
        "fires": {"fit": fit.height, "hold": hold.height},
        "runs": {k: v.height for k, v in runs.items()},
        "run_day_ha": {
            k: {
                "median": float(np.median(v["max_day_ha"].to_numpy())),
                "p90": float(np.quantile(v["max_day_ha"].to_numpy(), 0.9)),
            }
            for k, v in runs.items()
        },
        "start_ha_fit": starts,
        "start_ha_hold": [
            round(max(float(x), MIN_START_HA), 1)
            for x in np.quantile(runs["hold"]["a0_ha"].to_numpy(), qs)
        ],
        "fpa_fod_ignitions_fit": fod_fit.height,
        "q_rate": round(q_rate, 5),
        "q_product": round(q_product, 5),
    }


# ---- the model on the arena


@cache
def _arena() -> tuple[CAFireModel, np.ndarray, np.ndarray, np.ndarray]:
    """The arena at calibrated2 (slopes are the slow part), its fuels, roads and start cells."""
    m, cfg = land(ARENA), load_config([CAL2])
    fuel = m["fuel"].copy()
    fuel[m["homes"] > 0] = FUEL_NAMES.index("developed")
    road = m["road"] > 0
    fuel[road] = FUEL_NAMES.index("grass")
    model = CAFireModel(fuel, m["elevation"], 50.0, cfg.fire, road=road)
    ok = fuel != FUEL_NAMES.index("nonburnable")
    ok[:MARGIN], ok[-MARGIN:], ok[:, :MARGIN], ok[:, -MARGIN:] = False, False, False, False
    return model, fuel, road, np.argwhere(ok)


def overrides(p: Params) -> list[str]:
    scale, c2, mx, rate, burn = p
    return [
        f"fire.run.p_scale={scale}",
        f"fire.run.burn_scale={burn}",
        f"fire.run.wind_c2={c2}",
        f"fire.run.moisture_extinction={mx}",
        f"fire.run.spread_rate_per_ms={rate}",
    ]


@cache
def _ticks() -> int:
    return load_config([CAL2]).event.max_ticks  # 12 hours


@cache
def _model(p: Params | None) -> tuple[CAFireModel, np.ndarray]:
    """The arena with run setting p (None: the ordinary calibrated2 spread)."""
    base, fuel, road, _ = _arena()
    cfg = load_config([CAL2], overrides(p) if p else [])
    fc = run_config(cfg.fire) if p else cfg.fire
    model = copy.copy(base)
    model.cfg = fc
    bp = np.array([fc.fuels[n].base_p for n in FUEL_NAMES], np.float32)[fuel]
    model.base_p = np.where(road, bp * fc.road_factor, bp).astype(np.float32)
    model.burn_ticks = np.array([fc.fuels[n].burn_ticks for n in FUEL_NAMES], np.int16)[fuel]
    offs = np.array([fc.fuels[n].moisture_offset for n in FUEL_NAMES], np.float32)
    return model, offs[fuel]


def grow(args: tuple[Params | None, float, int, str]) -> float:
    """Growth (ha) in 12 hours from an established fire of start_ha (0: one burning cell)."""
    p, start_ha, draw, preset = args
    model, moist = _model(p)
    starts = _arena()[3]
    rng = np.random.default_rng([11, draw])
    at = starts[rng.integers(len(starts))]
    w = model.cfg.weather_presets[preset]
    recept = model.receptivity(model.moisture_factor(moist, w))
    state = model.new_state(at[None], recept, w, rng)
    patch = np.zeros(model.shape, bool)
    if start_ha > 0:
        radius = math.sqrt(start_ha / CELL_HA / math.pi)
        start_patch(state, (float(at[0]), float(at[1])), radius, model.burn_ticks)
        patch = state.status != UNBURNED
    for _ in range(_ticks()):
        if not state.active:
            break
        model.step(state)
    grown = (state.status != UNBURNED) & ~patch  # with no patch, includes the ignition cell
    return float(grown.sum() * CELL_HA)


def simulate(params: list[Params], starts: list[float], draws: int, seed0: int) -> pl.DataFrame:
    """Every setting on the same draws: start size i % len(starts), start cell from the draw."""
    jobs = [
        (p, starts[i % len(starts)], seed0 + i, "extreme") for p in params for i in range(draws)
    ]
    with process_pool() as ex:
        rows = list(ex.map(grow, jobs, chunksize=4))
    return pl.DataFrame(
        [
            {**dict(zip(KEYS, p, strict=True)), "draw": d - seed0, "start_ha": s, "grown_ha": g}
            for (p, s, d, _), g in zip(jobs, rows, strict=True)
        ]
    )


def summarise(sim: pl.DataFrame, target: dict[str, float]) -> pl.DataFrame:
    return (
        sim.group_by(KEYS)
        .agg(
            pl.col("grown_ha").median().alias("median"),
            pl.col("grown_ha").quantile(0.9, "linear").alias("p90"),
        )
        .with_columns(
            (
                (pl.col("median").clip(lower_bound=CELL_HA) / target["median"]).log() ** 2
                + (pl.col("p90").clip(lower_bound=CELL_HA) / target["p90"]).log() ** 2
            ).alias("loss")
        )
        .sort(["loss", *KEYS])
    )


def pick(search: pl.DataFrame) -> Params:
    """Best loss; ties within 1% go to the slowest setting (plan: Deviations 4)."""
    lo = float(np.min(search["loss"].to_numpy()))
    r = search.filter(pl.col("loss") <= lo * 1.01 + 1e-12).sort(["p_scale", "rate", "loss"])
    row = r.row(0, named=True)
    return (row["p_scale"], row["wind_c2"], row["extinction"], row["rate"], int(row["burn"]))


# ---- tests


def small_fires() -> dict[str, object]:
    """Test 2: single-cell fires with the ordinary settings, against FPA-FOD's shares."""
    jobs = [(None, 0.0, 5000 + i, k) for k in ("dry", "extreme") for i in range(TEST_DRAWS)]
    with process_pool() as ex:
        grown = list(ex.map(grow, jobs, chunksize=4))
    size = np.array(grown)  # final size, the ignition cell included
    fod = pl.read_csv(HIST / "fire_history_fpa_fod.csv", infer_schema_length=None)["fire_size_ha"]
    out: dict[str, object] = {}
    for ha in (0.4, 40.0):
        model, real = float((size > ha).mean()), float(np.mean(fod.to_numpy() > ha))
        ratio = model / real if real else float("nan")
        out[f"past {ha:g} ha"] = {
            "model": round(model, 4),
            "fpa_fod": round(real, 4),
            "ratio": round(ratio, 2),
            "met": 0.5 <= ratio <= 2,
        }
    return out


def roosevelt(p: Params) -> dict[str, object]:
    """Test 3: Roosevelt's 23 September from the morning outline, with the run settings."""
    day = next(d for d in days("roosevelt") if d.label == "Roosevelt, 23 Sep")
    scale, c2, mx, rate, burn = p
    cal = load_config([CAL2]).fire
    base_rel = (round(0.1 * scale, 6), c2, mx, rate, 4 * burn)  # calibrated2: p x0.1, burn x4
    base = FireConfig()
    assert cal.wind_c2 == 0.4 and all(  # those multipliers
        cal.fuels[n].burn_ticks == 4 * base.fuels[n].burn_ticks
        for n in base.fuels
        if n != "nonburnable"
    )
    _, grew = masks(day)
    ha, sr = [], []
    for s in range(16):
        g = run_day(day, base_rel, s)
        ha.append(float(g.sum() * CELL_HA))
        sr.append(sorensen(g, grew))
    blind = sorensen(baseline(day), grew)
    ratio = float(np.median(ha)) / day.observed_ha
    return {
        "observed_ha": day.observed_ha,
        "model_median_ha": round(float(np.median(ha)), 1),
        "area_ratio": round(ratio, 3),
        "sorensen_model": round(float(np.mean(sr)), 3),
        "sorensen_direction_blind": round(blind, 3),
        "met_where": float(np.mean(sr)) > blind,
        "met_area": 1 / 3 <= ratio <= 3,
    }


def large_fire_frequency() -> dict[str, object]:
    """Test 4: fires over 400 ha a year in the box, 2001-2020, FIRED against MTBS."""
    d = fired().filter(pl.col("year").is_between(2001, 2020))
    m = pl.read_csv(HIST / "fire_history_mtbs.csv").filter(pl.col("year").is_between(2001, 2020))
    f_rate = d.filter(pl.col("area_ha") > 400).height / 20
    m_rate = m.filter(pl.col("area_ha") > 400).height / 20
    m_wild = m.filter((pl.col("area_ha") > 400) & (pl.col("incid_type") == "Wildfire")).height / 20
    ratio = f_rate / m_rate
    return {
        "fired_per_year": round(f_rate, 2),
        "mtbs_per_year": round(m_rate, 2),
        "mtbs_wildfire_only_per_year": round(m_wild, 2),
        "ratio": round(ratio, 2),
        "met": 1 / 1.5 <= ratio <= 1.5,
    }


# ---- outputs


def fitted_yaml(p: Params, rec: dict[str, object], factor: float = 1.0) -> dict[str, object]:
    scale, c2, mx, rate, burn = p
    q = float(rec["q_rate"]) * factor  # type: ignore[arg-type]
    return {
        "fire": {
            "run": {
                "p_scale": scale,
                "burn_scale": burn,
                "wind_c2": c2,
                "moisture_extinction": mx,
                "spread_rate_per_ms": rate,
            }
        },
        "event": {
            "run_probability": {k: round(q * v, 5) for k, v in WEATHER_SPLIT.items()},
            "run_start_ha": rec["start_ha_fit"],
        },
    }


def write_yaml(p: Params, rec: dict[str, object]) -> None:
    head = (
        "# Run events sized from regional fire history (analysis/fit_runs.py, plan:\n"
        "# analysis/plan_blowups.md). Generated; do not edit by hand. Layer on the second\n"
        "# calibration:  -c configs/fire/calibrated2.yaml -c configs/fire/runs_fitted.yaml\n"
        f"# q = {rec['q_rate']} a fire event (FIRED runs per year / FPA-FOD ignitions per year,\n"
        "# 2001-2014), split dry q/2 and extreme 1.5q. Run spread fitted on FIRED's 2001-2014 run\n"
        "# days on the Togwotee map; start sizes are quantiles of the fit fires' estimated size\n"
        "# before their run.\n"
    )
    OUT_YAML.write_text(head + yaml.safe_dump(fitted_yaml(p, rec), sort_keys=True))
    write_overlays(rec)


def write_overlays(rec: dict[str, object]) -> None:
    """q at half and double, layered after runs_fitted.yaml (the plan's sensitivity check)."""
    q = float(rec["q_rate"])  # type: ignore[arg-type]
    for k, f in SENSITIVITY.items():
        if f == 1.0:
            continue
        doc = {
            "event": {"run_probability": {w: round(q * f * v, 5) for w, v in WEATHER_SPLIT.items()}}
        }
        path = OUT_YAML.with_name(f"runs_fitted_q_{k}.yaml")
        head = f"# Generated by analysis/fit_runs.py: run probability at {f:g}x the fitted q.\n"
        path.write_text(head + yaml.safe_dump(doc, sort_keys=True))


def figure(search: pl.DataFrame, test: pl.DataFrame, rec: dict[str, object], path: Path) -> None:
    f, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4))
    rd: dict[str, dict[str, float]] = rec["run_day_ha"]  # type: ignore[assignment]
    a.scatter(search["median"], search["p90"], s=10, color=GRAY, label="Run settings tried")
    best = search.row(0, named=True)
    a.scatter([best["median"]], [best["p90"]], s=40, color=BLUE, zorder=3, label="Picked")
    a.scatter(
        [rd["fit"]["median"]],
        [rd["fit"]["p90"]],
        marker="x",
        s=60,
        color=INK,
        label="FIRED 2001-14",
    )
    a.scatter(
        [rd["hold"]["median"]],
        [rd["hold"]["p90"]],
        marker="+",
        s=80,
        color=ORANGE,
        label="FIRED 2015-21 (held out)",
    )
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("Median 12-hour growth (ha)")
    a.set_ylabel("90th percentile (ha)")
    a.set_title("Run settings against FIRED's run days", loc="left", color=INK)
    a.legend(frameon=False, fontsize=8, loc="upper left")
    clean(a, "both")
    xs = np.sort(test["grown_ha"].to_numpy())
    b.plot(xs, 1 - np.arange(len(xs)) / len(xs), color=BLUE, lw=2, label="Model, picked setting")
    for k, c, ls in (("fit", INK, "-"), ("hold", ORANGE, "--")):
        b.axvline(rd[k]["median"], color=c, ls=ls, lw=1)
        b.axvline(rd[k]["p90"], color=c, ls=ls, lw=1)
    b.set_xscale("log")
    b.set_xlabel("12-hour growth (ha); lines: FIRED median and 90th percentile")
    b.set_ylabel("Share of runs at least this big")
    b.set_title("Held-out start sizes, 64 draws", loc="left", color=INK)
    clean(b, "both")
    finish(
        f,
        path,
        "Run events fitted to FIRED's biggest fire days in the Greater Yellowstone box",
        f"Run day: a fire's biggest day, when in the top 5% of fire-days ({rec['threshold_ha']} ha "
        "or more). Model: 12 hours under the extreme preset on the Togwotee map.\n"
        "Real fire records (FIRED, MODIS burned area) and land (LANDFIRE, USGS); "
        "the model's fire spread.",
        head=0.3,
    )


def main(out: Path, reuse: bool = False) -> None:
    setup()
    out.mkdir(parents=True, exist_ok=True)
    rec = record()
    print(json.dumps(rec, indent=1))
    rd: dict[str, dict[str, float]] = rec["run_day_ha"]  # type: ignore[assignment]
    grid = list(itertools.product(*GRID.values()))
    if reuse and (out / "search_draws.csv").exists():  # the search takes about half an hour
        sim = pl.read_csv(out / "search_draws.csv")
    else:
        sim = simulate(grid, rec["start_ha_fit"], DRAWS, 0)  # type: ignore[arg-type]
        sim.write_csv(out / "search_draws.csv", float_precision=2)
    search = summarise(sim, rd["fit"])
    search.write_csv(out / "search.csv", float_precision=4)
    p = pick(search)
    if reuse and (out / "held_out_draws.csv").exists():
        held = pl.read_csv(out / "held_out_draws.csv")
    else:
        held = simulate([p], rec["start_ha_hold"], TEST_DRAWS, 1000)  # type: ignore[arg-type]
        held.write_csv(out / "held_out_draws.csv", float_precision=2)
    m50 = float(np.median(held["grown_ha"].to_numpy()))
    m90 = float(np.quantile(held["grown_ha"].to_numpy(), 0.9))
    r50, r90 = m50 / rd["hold"]["median"], m90 / rd["hold"]["p90"]
    tests = {
        "1 run-day size, held out": {
            "model_median": round(m50, 1),
            "model_p90": round(m90, 1),
            "fired_median": rd["hold"]["median"],
            "fired_p90": rd["hold"]["p90"],
            "ratios": [round(r50, 2), round(r90, 2)],
            "met": all(0.5 <= r <= 2 for r in (r50, r90)),
        },
        "2 small fires": small_fires(),
        "3 Roosevelt 23 Sep": roosevelt(p),
        "4 large-fire frequency": large_fire_frequency(),
    }
    result = {"record": rec, "pick": dict(zip(KEYS, p, strict=True)), "tests": tests}
    (out / "fit.json").write_text(json.dumps(result, indent=2) + "\n")
    write_yaml(p, rec)
    figure(search, held, rec, out / "fit_runs.png")
    with pl.Config(tbl_rows=12, tbl_width_chars=200, float_precision=2):
        print(search.head(10))
    print(json.dumps({"pick": result["pick"], "tests": tests}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "analysis/figures/fit_runs")
    ap.add_argument("--reuse", action="store_true", help="reuse saved search and held-out draws")
    a = ap.parse_args()
    main(a.out, a.reuse)
