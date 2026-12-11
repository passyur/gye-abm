"""Build the maps and daily fire outlines used to calibrate the fire model.

    uv run python fit/prepare_fires.py   # -> configs/validation/fires_{roosevelt,togwotee}.npz

Two areas (docs/fire_calibration.md has the links; files under ``cache/downloads``, not committed):

* **roosevelt**: the 2018 Roosevelt Fire around Hoback Ranches, the same window as
  ``prepare_roosevelt.py``; LANDFIRE 2016 fuels (before the fire); daily outlines 23 Sept-1 Oct.
  Used to calibrate.
* **togwotee**: the 2024 Fish Creek and Pack Trail fires near Togwotee Pass; LANDFIRE 2023 fuels
  (before both); daily outlines 3-8 Sept and 5 Oct. Kept out of the calibration, to test it.

Each npz holds the land (elevation, fuel, road, homes), one mask per outline (``o_<id>``), and in
``meta`` the fire days: which outlines burned before, which outline marks the end, and the local
start and end times.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.path import Path as Ring
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))

from prepare_map import HIGHWAY, HOME_M2, LOCAL, _lines, _tiff, albers, fuel_class, lonlat, utm12

from gye_abm.world.landscape import line_cells_4

ROOT = Path(__file__).resolve().parents[1]
CELL = 50.0
MDT = dt.timezone(dt.timedelta(hours=-6))


@dataclass(frozen=True)
class Area:
    name: str
    centre: tuple[float, float]  # lon, lat
    rows: int
    cols: int
    elevation: tuple[str, ...]
    fuels: str
    roads: tuple[str, ...]
    outlines: tuple[str, ...]
    local_times: bool  # GeoMAC stores local time as if UTC; WFIGS stores UTC
    station: str
    weather: tuple[str, ...]
    days: tuple[tuple[tuple[int, ...], int], ...]  # (outlines burned before, outline at the end)


AREAS = {
    "roosevelt": Area(
        "roosevelt",
        (-110.25, 43.095),
        310,
        450,
        ("elevation/USGS_1_n44w111.tif",),
        "roosevelt/fuels/LF2016_FBFM40_roosevelt.tif",
        ("roosevelt/roads/tl_2024_56035_roads.zip",),
        (
            "roosevelt/outlines/roosevelt_20180923.geojson",
            "roosevelt/outlines_days/roosevelt_days.geojson",
        ),
        True,
        "Pinedale airport (PNA)",
        ("roosevelt/weather_days/PNA_20180921_1001.csv",),
        (
            ((5673,), 5672),
            ((5672,), 278),
            ((278,), 425),
            ((425,), 590),
            ((590,), 742),
            ((742,), 767),
            ((767,), 760),
            ((760,), 442),
        ),
    ),
    "togwotee": Area(
        "togwotee",
        (-110.09, 43.635),
        640,
        600,
        ("elevation/USGS_1_n44w111.tif", "togwotee/elevation/USGS_1_n44w110.tif"),
        "togwotee/fuels/LF2023_FBFM40_togwotee.tif",
        ("roads/tl_2024_56039_roads.zip", "togwotee/roads/tl_2024_56013_roads.zip"),
        ("togwotee/outlines/fishcreek_packtrail.geojson",),
        False,
        "Dubois airport (DUB)",
        ("togwotee/weather/DUB_20240902_0910.csv", "togwotee/weather/DUB_20241004_1008.csv"),
        (
            ((19327,), 19426),
            ((19426,), 19518),
            ((19518,), 20642),
            ((20642,), 20732),
            ((20732,), 21085),
            ((23063, 23045), 23079),  # Pack Trail; its 6 Oct outline takes in Fish Creek
        ),
    ),
}


class Grid:
    def __init__(self, a: Area) -> None:
        self.rows, self.cols = a.rows, a.cols
        cx, cy = (float(v) for v in utm12(np.array(a.centre[0]), np.array(a.centre[1])))
        self.west = round(cx / CELL) * CELL - a.cols * CELL / 2
        self.north = round(cy / CELL) * CELL + a.rows * CELL / 2

    def cell(self, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y = utm12(lon, lat)
        return (
            np.floor((self.north - y) / CELL).astype(int),
            np.floor((x - self.west) / CELL).astype(int),
        )

    def inside(self, r: np.ndarray, c: np.ndarray) -> np.ndarray:
        return (r >= 0) & (r < self.rows) & (c >= 0) & (c < self.cols)

    def centres_xy(self) -> tuple[np.ndarray, np.ndarray]:
        return np.meshgrid(
            self.west + (np.arange(self.cols) + 0.5) * CELL,
            self.north - (np.arange(self.rows) + 0.5) * CELL,
        )


def elevation(paths: list[Path], lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Bilinear from whichever 1-degree tile holds each point."""
    out = np.full(lon.shape, np.nan, np.float32)
    for p in paths:
        z, tie, px = _tiff(p)
        rc = np.array([(tie[4] - lat) / px[1] - 0.5, (lon - tie[3]) / px[0] - 0.5])
        here = (rc[0] >= 0) & (rc[0] <= z.shape[0] - 1) & (rc[1] >= 0) & (rc[1] <= z.shape[1] - 1)
        out[here] = ndimage.map_coordinates(z, rc[:, here], order=1)
    assert not np.isnan(out).any(), "a point is on no elevation tile"
    return out.round(1)


def fuels(path: Path, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    code, tie, px = _tiff(path)
    x, y = albers(lon, lat)
    r = np.floor((tie[4] - y) / px[1]).astype(int)
    c = np.floor((x - tie[3]) / px[0]).astype(int)
    assert r.min() >= 0 and c.min() >= 0 and r.max() < code.shape[0] and c.max() < code.shape[1]
    return fuel_class(code[r, c])


def roads(paths: list[Path], g: Grid) -> np.ndarray:
    """0 none, 1 local, 2 highway."""
    road = np.zeros((g.rows, g.cols), np.int8)
    for path in paths:
        for kind, p in _lines(path):
            level = 2 if kind in HIGHWAY else 1 if kind in LOCAL else 0
            if not level:
                continue
            r, c = g.cell(p[:, 0], p[:, 1])
            for i in range(len(r) - 1):
                if g.inside(r[i : i + 2], c[i : i + 2]).any():
                    a, b = (int(r[i]), int(c[i])), (int(r[i + 1]), int(c[i + 1]))
                    for u, v in line_cells_4(a, b):
                        if 0 <= u < g.rows and 0 <= v < g.cols:
                            road[u, v] = max(road[u, v], level)
    return road


def buildings(path: Path, g: Grid, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Home-sized buildings per cell."""
    box = (lon.min() - 0.01, lon.max() + 0.01, lat.min() - 0.01, lat.max() + 0.01)
    text = zipfile.ZipFile(path).read("Wyoming.geojson").decode()
    homes = np.zeros((g.rows, g.cols), np.int16)
    for m in re.finditer(r'"coordinates":\[\[(.*?)\]\]\]?', text):
        ring = m.group(1)
        if not box[0] < float(ring[: ring.index(",")].strip("[ ")) < box[1]:
            continue
        p = np.array(re.findall(r"(-?\d+\.\d+),(-?\d+\.\d+)", ring), float)
        if len(p) < 4 or not box[2] < p[0, 1] < box[3]:
            continue
        x, y = utm12(p[:, 0], p[:, 1])
        x, y = x - x[0], y - y[0]
        area = 0.5 * abs(float(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1])))
        r, c = g.cell(p[:-1, 0].mean(keepdims=True), p[:-1, 1].mean(keepdims=True))
        if g.inside(r, c)[0] and HOME_M2[0] <= area < HOME_M2[1]:
            homes[r[0], c[0]] += 1
    return homes


def outlines(paths: list[Path], g: Grid, local: bool) -> tuple[dict[int, np.ndarray], dict]:
    """Mask per outline (cell centres inside, rings even-odd) and its local time and acres."""
    x, y = g.centres_xy()
    pts = np.column_stack([x.ravel(), y.ravel()])
    masks, info = {}, {}
    for path in paths:
        for f in json.loads(path.read_text())["features"]:
            a = f["properties"]
            oid = int(a["OBJECTID"])
            ms = a.get("perimeterdatetime") or a.get("poly_PolygonDateTime")
            t = dt.datetime.fromtimestamp(ms / 1000, dt.UTC)
            t = t.replace(tzinfo=None) if local else t.astimezone(MDT).replace(tzinfo=None)
            geom = f["geometry"]
            polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
            inside = np.zeros(len(pts), bool)
            for poly in polys:
                for ring in poly:
                    q = np.asarray(ring, float)
                    rx, ry = utm12(q[:, 0], q[:, 1])
                    inside ^= Ring(np.column_stack([rx, ry])).contains_points(pts)
            masks[oid] = inside.reshape(g.rows, g.cols)
            acres = a.get("gisacres") or a.get("poly_GISAcres")
            info[oid] = {"local_time": t.isoformat(timespec="minutes"), "acres": round(acres)}
    return masks, info


def build(a: Area, src: Path, out: Path) -> dict:
    g = Grid(a)
    lon, lat = lonlat(*g.centres_xy())
    masks, info = outlines([src / p for p in a.outlines], g, a.local_times)
    ha = CELL * CELL / 1e4
    days = []
    for before, end in a.days:
        start = np.logical_or.reduce([masks[b] for b in before])
        grew = masks[end] & ~start
        days.append(
            {
                "before": list(before),
                "end": end,
                "start_time": max(info[b]["local_time"] for b in before),
                "end_time": info[end]["local_time"],
                "grew_ha_in_map": round(float(grew.sum() * ha)),
                "grew_ha_in_all": round((info[end]["acres"] - info[before[0]]["acres"]) / 2.471)
                if len(before) == 1
                else None,
            }
        )
    files = sorted(
        {src / p for p in (*a.elevation, a.fuels, *a.roads, *a.outlines, *a.weather)}
        | {src / "buildings/Wyoming.geojson.zip"}
    )
    meta = {
        "area": a.name,
        "crs": "UTM zone 12N, GRS80",
        "west": g.west,
        "north": g.north,
        "cell_m": CELL,
        "station": a.station,
        "weather": list(a.weather),
        "outlines": {str(k): v for k, v in sorted(info.items())},
        "days": days,
        "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in files},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        elevation=elevation([src / p for p in a.elevation], lon, lat),
        fuel=fuels(src / a.fuels, lon, lat),
        road=roads([src / p for p in a.roads], g),
        homes=buildings(src / "buildings/Wyoming.geojson.zip", g, lon, lat),
        **{f"o_{k}": v for k, v in masks.items()},
        meta=np.array(json.dumps(meta, sort_keys=True)),
    )
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=ROOT / "cache" / "downloads")
    ap.add_argument("--out", type=Path, default=ROOT / "configs" / "validation")
    a = ap.parse_args()
    for area in AREAS.values():
        path = a.out / f"fires_{area.name}.npz"
        meta = build(area, a.src, path)
        print(area.name, path.name, hashlib.sha256(path.read_bytes()).hexdigest()[:16])
        for d in meta["days"]:
            print("  ", d)


if __name__ == "__main__":
    main()
