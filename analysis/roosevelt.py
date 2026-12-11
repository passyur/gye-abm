# %% [markdown]
# # Check: does the fire model reproduce the Roosevelt Fire's run on 23 September 2018?
#
# Questions written down in `analysis/plan_roosevelt.md` before the runs.
#
#     uv run python fit/prepare_roosevelt.py     # once, from the downloads
#     uv run python analysis/roosevelt.py
#
# Real fire, real land, the model's fire spread. No households.

# %%
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis._style import BLUE, GRAY, INK, MUTED, SEQ, clean, finish, setup
from gye_abm.config import FUEL_NAMES, Config, WeatherPreset, load_config
from gye_abm.parallel import process_pool
from gye_abm.world.fire import BURNED, BURNING, CAFireModel

MAP = Path("configs/validation/roosevelt_sept23.npz")
SEEDS = range(16)
TICKS = 144  # 12 hours of 5 minutes
TICK_H = 5 / 60
HA = 0.25  # one 50 m cell
PINEDALE = {"wind_speed_ms": 8.5, "wind_dir_deg": 50.0, "wind_dir_sd_deg": 0.0, "moisture": 0.04}
SETTINGS: dict[str, tuple[str, dict[str, float], list[str]]] = {
    # name: (preset to start from, changes to it, config overrides)
    "normal": ("normal", {}, []),
    "dry": ("dry", {}, []),
    "extreme": ("extreme", {}, []),
    "Pinedale afternoon": ("extreme", PINEDALE, []),
    "no wind": ("extreme", PINEDALE | {"wind_speed_ms": 0.0}, []),
    "roads not damping": ("extreme", PINEDALE, ["fire.road_factor=1.0"]),
}


def load(path: Path = MAP) -> dict[str, np.ndarray]:
    z = np.load(path)
    return {k: z[k] for k in z.files}


def world(m: dict[str, np.ndarray], cfg: Config) -> tuple[CAFireModel, np.ndarray]:
    """The fire model on the real map, built the way the landscape builds it: homes are developed
    cells, roads are grass verges that ``road_factor`` damps. Returns the model and moisture."""
    fuel = m["fuel"].copy()
    fuel[m["homes"] > 0] = FUEL_NAMES.index("developed")
    road = m["road"] > 0
    fuel[road] = FUEL_NAMES.index("grass")
    offs = np.array([cfg.fire.fuels[n].moisture_offset for n in FUEL_NAMES], np.float32)
    model = CAFireModel(fuel, m["elevation"], 50.0, cfg.fire, road=road)
    return model, offs[fuel]


def edge(start: np.ndarray) -> np.ndarray:
    """Cells of the start outline next to unburned land in the map."""
    return start & ndimage.binary_dilation(~start, np.ones((3, 3), bool)) & ~_border(start.shape)


def _border(shape: tuple[int, ...]) -> np.ndarray:
    b = np.zeros(shape, bool)
    b[0, :] = b[-1, :] = b[:, 0] = b[:, -1] = True
    return b


def sorensen(a: np.ndarray, b: np.ndarray) -> float:
    n = int(a.sum() + b.sum())
    return 2 * int((a & b).sum()) / n if n else float("nan")


def run(args: tuple[str, int]) -> dict[str, object]:
    """One seed of one setting: growth per tick, and the growth when it first matches observed."""
    name, seed = args
    m = load()
    preset, change, over = SETTINGS[name]
    cfg = load_config(None, over)
    w = cfg.fire.weather_presets[preset].model_copy(update=change)
    assert isinstance(w, WeatherPreset)
    model, moist = world(m, cfg)
    start, observed = m["start"], m["end"] & ~m["start"]
    target = int(observed.sum())
    rng = np.random.default_rng([2018, 923, seed])
    recept = model.receptivity(model.moisture_factor(moist, w))
    state = model.new_state(np.argwhere(edge(start)), recept, w, rng)
    state.status[start & (state.status != BURNING)] = BURNED
    grown, at_match, matched_tick = [], None, None
    for t in range(TICKS):
        model.step(state)
        g = (state.status != 0) & ~start
        grown.append(int(g.sum()))
        if at_match is None and grown[-1] >= target:
            at_match, matched_tick = g.copy(), t + 1
    final = (state.status != 0) & ~start
    at = at_match if at_match is not None else final
    return {
        "setting": name,
        "seed": seed,
        "grown": grown,
        "final": final,
        "matched_hours": None if matched_tick is None else matched_tick * TICK_H,
        "sorensen": sorensen(at, observed),
        "homes": int(m["homes"][at].sum()),
    }


def buffer_baseline(m: dict[str, np.ndarray]) -> np.ndarray:
    """Direction-blind: burnable cells nearest the start outline, as many as the observed growth."""
    start, observed = m["start"], m["end"] & ~m["start"]
    d = ndimage.distance_transform_edt(~start)
    ok = (~start) & (m["fuel"] != FUEL_NAMES.index("nonburnable"))
    order = np.argsort(np.where(ok, d, np.inf), axis=None, kind="stable")[: int(observed.sum())]
    out = np.zeros(start.shape, bool)
    out.flat[order] = True
    return out


def q(x: np.ndarray, p: float) -> float:
    return float(np.quantile(x, p))


def summarise(rows: list[dict[str, object]], m: dict[str, np.ndarray]) -> pl.DataFrame:
    observed = m["end"] & ~m["start"]
    base = buffer_baseline(m)
    out = []
    for name in SETTINGS:
        r = [x for x in rows if x["setting"] == name]
        g12 = np.array([x["grown"][-1] for x in r], float) * HA  # type: ignore[index]
        curve = np.median(np.array([x["grown"] for x in r], float), axis=0) * HA
        hit = np.nonzero(curve >= observed.sum() * HA)[0]
        s = np.array([x["sorensen"] for x in r], float)
        h = np.array([x["homes"] for x in r], float)
        out.append(
            {
                "setting": name,
                "grown_12h_ha": float(np.median(g12)),
                "grown_lo": q(g12, 0.1),
                "grown_hi": q(g12, 0.9),
                "median_reaches_observed_h": float((hit[0] + 1) * TICK_H) if len(hit) else None,
                "sorensen": float(np.median(s)),
                "sorensen_lo": q(s, 0.1),
                "sorensen_hi": q(s, 0.9),
                "homes": float(np.median(h)),
                "homes_lo": q(h, 0.1),
                "homes_hi": q(h, 0.9),
            }
        )
    out.append(
        {
            "setting": "direction-blind baseline",
            "grown_12h_ha": float(observed.sum() * HA),
            "sorensen": sorensen(base, observed),
            "homes": float(m["homes"][base].sum()),
        }
    )
    out.append(
        {
            "setting": "observed",
            "grown_12h_ha": float(observed.sum() * HA),
            "sorensen": 1.0,
            "homes": float(m["homes"][observed].sum()),
        }
    )
    return pl.DataFrame(out, infer_schema_length=None)


def figure(rows: list[dict[str, object]], m: dict[str, np.ndarray], path: Path) -> None:
    start, observed = m["start"], m["end"] & ~m["start"]
    f, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.45, 1]})
    share = np.mean([x["final"] for x in rows if x["setting"] == "Pinedale afternoon"], axis=0)
    a.imshow(np.ma.masked_where(~start, start), cmap=ListedColormap([GRAY]), interpolation="none")
    a.imshow(np.ma.masked_less(share, 0.05), cmap=SEQ, vmin=0, vmax=1, interpolation="none")
    a.contour(observed, [0.5], colors=INK, linewidths=1.0)
    r, c = np.nonzero(m["homes"])
    a.scatter(c, r, s=1.5, color=MUTED, linewidths=0)
    a.set_xticks([])
    a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
    a.set_title("Where it burned: Pinedale afternoon, 12 hours", loc="left", color=INK)
    a.legend(
        handles=[
            Patch(color=GRAY, label="Burned by 04:40"),
            Line2D([], [], color=INK, lw=1, label="Burned 04:40-21:23"),
            Patch(color=BLUE, label="Model: share of runs burning a cell"),
            Line2D([], [], color=MUTED, marker=".", lw=0, label="Building"),
        ],
        loc="lower right",
        frameon=True,
        fontsize=7,
    )
    hours = (np.arange(TICKS) + 1) * TICK_H
    for name, color, lw in (
        ("Pinedale afternoon", BLUE, 2.0),
        ("extreme", INK, 1.2),
        ("dry", MUTED, 1.2),
        ("normal", GRAY, 1.2),
    ):
        g = np.array([x["grown"] for x in rows if x["setting"] == name], float) * HA
        b.fill_between(hours, *np.quantile(g, [0.1, 0.9], axis=0), color=color, alpha=0.12, lw=0)
        b.plot(hours, np.median(g, axis=0), color=color, lw=lw)
        b.text(hours[-1] + 0.15, np.median(g[:, -1]), name, color=INK, fontsize=7, va="center")
    b.axhline(observed.sum() * HA, color=INK, lw=0.8, ls=(0, (3, 2)))
    b.text(0.2, observed.sum() * HA, "observed, 04:40-21:23", color=INK, fontsize=7, va="bottom")
    b.set_xlim(0, 15)
    b.set_xlabel("Hours of model fire")
    b.set_ylabel("Area burned beyond the 04:40 outline, ha")
    b.set_title("How far: median of 16 runs, 10th-90th percentile", loc="left", color=INK)
    clean(b, "y")
    finish(
        f,
        path,
        "The model's fire against the Roosevelt Fire's run into Hoback Ranches, 23 September 2018",
        "Real fire and land: GeoMAC outlines, LANDFIRE 2016, USGS, US Census, Microsoft buildings. "
        "Model fire spread, no firefighting.\nWeather from Pinedale airport, 45 km away. "
        "North is up; the map is 22.5 km across.",
    )


def main(out: Path) -> None:
    setup()
    m = load()
    jobs = [(name, s) for name in SETTINGS for s in SEEDS]
    with process_pool() as ex:
        rows = list(ex.map(run, jobs))
    table = summarise(rows, m)
    out.mkdir(parents=True, exist_ok=True)
    table.write_csv(out / "roosevelt.csv", float_precision=3)
    figure(rows, m, out / "roosevelt.png")
    with pl.Config(tbl_rows=20, tbl_width_chars=200, float_precision=2):
        print(table)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("analysis/figures/roosevelt"))
    main(ap.parse_args().out)
