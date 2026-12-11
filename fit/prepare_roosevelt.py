"""Build the map for checking fire spread against the 2018 Roosevelt Fire's run on September 23.

    uv run python fit/prepare_roosevelt.py      # writes configs/validation/roosevelt_sept23.npz

Needs these files under ``cache/downloads`` (not committed; docs/roosevelt_fire.md has the links):

* ``elevation/USGS_1_n44w111.tif``: USGS 3DEP, 1 arc-second
* ``roosevelt/fuels/LF2016_FBFM40_roosevelt.tif``: LANDFIRE 2016 fuel models, before the fire
* ``roosevelt/roads/tl_2024_56035_roads.zip``: US Census TIGER/Line 2024, Sublette County
* ``roosevelt/outlines/roosevelt_20180923.geojson``: the GeoMAC outlines at 04:40 and 21:23 that day
* ``buildings/Wyoming.geojson.zip``: Microsoft building footprints (ODbL)

The grid is UTM zone 12N, north up, 50 m cells, over Hoback Ranches and the fire's east edge.
It stops at 43.02 N because the elevation tile does.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
from matplotlib.path import Path as Ring

sys.path.insert(0, str(Path(__file__).resolve().parent))

from prepare_map import HIGHWAY, HOME_M2, LOCAL, _lines, _tiff, albers, elevation, fuel_class, utm12

from gye_abm.world.landscape import line_cells_4

ROOT = Path(__file__).resolve().parents[1]
CENTRE = (-110.25, 43.095)  # lon/lat
ROWS, COLS, CELL = 310, 450, 50.0
START, END = 5673, 5672  # GeoMAC OBJECTIDs: 04:40 (mixed methods) and 21:23 (infrared), Sept 23


class Grid:
    def __init__(self) -> None:
        cx, cy = (float(v) for v in utm12(np.array(CENTRE[0]), np.array(CENTRE[1])))
        self.west = round(cx / CELL) * CELL - COLS * CELL / 2
        self.north = round(cy / CELL) * CELL + ROWS * CELL / 2

    def cell(self, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y = utm12(lon, lat)
        return (
            np.floor((self.north - y) / CELL).astype(int),
            np.floor((x - self.west) / CELL).astype(int),
        )

    def centres_xy(self) -> tuple[np.ndarray, np.ndarray]:
        x, y = np.meshgrid(
            self.west + (np.arange(COLS) + 0.5) * CELL, self.north - (np.arange(ROWS) + 0.5) * CELL
        )
        return x, y

    def centres(self) -> tuple[np.ndarray, np.ndarray]:
        from prepare_map import lonlat

        return lonlat(*self.centres_xy())


def inside(r: np.ndarray, c: np.ndarray) -> np.ndarray:
    return (r >= 0) & (r < ROWS) & (c >= 0) & (c < COLS)


def fuels(path: Path, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    code, tie, px = _tiff(path)
    x, y = albers(lon, lat)
    r = np.floor((tie[4] - y) / px[1]).astype(int)
    c = np.floor((x - tie[3]) / px[0]).astype(int)
    return fuel_class(code[r, c])


def roads(path: Path, g: Grid) -> np.ndarray:
    """0 none, 1 local, 2 highway."""
    road = np.zeros((ROWS, COLS), np.int8)
    for kind, p in _lines(path):
        level = 2 if kind in HIGHWAY else 1 if kind in LOCAL else 0
        if not level:
            continue
        r, c = g.cell(p[:, 0], p[:, 1])
        for i in range(len(r) - 1):
            if inside(r[i : i + 2], c[i : i + 2]).any():
                for a, b in line_cells_4((int(r[i]), int(c[i])), (int(r[i + 1]), int(c[i + 1]))):
                    if 0 <= a < ROWS and 0 <= b < COLS:
                        road[a, b] = max(road[a, b], level)
    return road


def buildings(path: Path, g: Grid, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Home-sized buildings per cell."""
    box = (lon.min() - 0.01, lon.max() + 0.01, lat.min() - 0.01, lat.max() + 0.01)
    text = zipfile.ZipFile(path).read("Wyoming.geojson").decode()
    homes = np.zeros((ROWS, COLS), np.int16)
    for m in re.finditer(r'"coordinates":\[\[(.*?)\]\]\]?', text):
        ring = m.group(1)
        x0 = float(ring[: ring.index(",")].strip("[ "))
        if not box[0] < x0 < box[1]:
            continue
        p = np.array(re.findall(r"(-?\d+\.\d+),(-?\d+\.\d+)", ring), float)
        if len(p) < 4 or not box[2] < p[0, 1] < box[3]:
            continue
        x, y = utm12(p[:, 0], p[:, 1])
        x, y = x - x[0], y - y[0]
        area = 0.5 * abs(float(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1])))
        r, c = g.cell(p[:-1, 0].mean(keepdims=True), p[:-1, 1].mean(keepdims=True))
        if inside(r, c)[0] and HOME_M2[0] <= area < HOME_M2[1]:
            homes[r[0], c[0]] += 1
    return homes


def outline(path: Path, objectid: int, g: Grid) -> np.ndarray:
    """Cells whose centre is inside the outline. Rings are combined even-odd, so holes stay out."""
    for f in json.loads(path.read_text())["features"]:
        if f["properties"]["OBJECTID"] != objectid:
            continue
        geom = f["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        x, y = g.centres_xy()
        pts = np.column_stack([x.ravel(), y.ravel()])
        out = np.zeros(len(pts), bool)
        for poly in polys:
            for ring in poly:
                q = np.asarray(ring, float)
                rx, ry = utm12(q[:, 0], q[:, 1])
                out ^= Ring(np.column_stack([rx, ry])).contains_points(pts)
        return out.reshape(ROWS, COLS)
    raise KeyError(objectid)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=ROOT / "cache" / "downloads")
    ap.add_argument("--out", type=Path, default=ROOT / "configs/validation/roosevelt_sept23.npz")
    a = ap.parse_args()
    d, g = a.src, Grid()
    lon, lat = g.centres()
    files = [
        d / "elevation/USGS_1_n44w111.tif",
        d / "roosevelt/fuels/LF2016_FBFM40_roosevelt.tif",
        d / "roosevelt/roads/tl_2024_56035_roads.zip",
        d / "roosevelt/outlines/roosevelt_20180923.geojson",
        d / "buildings/Wyoming.geojson.zip",
    ]
    meta = {
        "place": "Hoback Ranches, Wyoming: Roosevelt Fire, 23 September 2018",
        "crs": "UTM zone 12N, GRS80",
        "west": g.west,
        "north": g.north,
        "cell_m": CELL,
        "start": "GeoMAC 5673, 2018-09-23 04:40, mixed methods, 39,312 acres in all",
        "end": "GeoMAC 5672, 2018-09-23 21:23, infrared, 48,348 acres in all",
        "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in files},
    }
    start, end = outline(files[3], START, g), outline(files[3], END, g)
    homes = buildings(files[4], g, lon, lat)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.out,
        elevation=elevation(d, lon, lat),
        fuel=fuels(files[1], lon, lat),
        road=roads(files[2], g),
        homes=homes,
        start=start,
        end=end,
        meta=np.array(json.dumps(meta, sort_keys=True)),
    )
    print(json.dumps(meta, indent=2))
    ha = CELL * CELL / 1e4
    print(f"start {start.sum() * ha:.0f} ha, end {end.sum() * ha:.0f} ha in the window")
    grew, lost = int((end & ~start).sum()), int((start & ~end).sum())
    print(f"grew {grew * ha:.0f} ha; start cells outside the end outline: {lost}")
    print("homes", int(homes.sum()), "in burned growth", int(homes[end & ~start].sum()))
    print(a.out.name, hashlib.sha256(a.out.read_bytes()).hexdigest()[:16], a.out.stat().st_size)


if __name__ == "__main__":
    main()
