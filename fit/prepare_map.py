"""Turn public map files into one small file the model can load.

    uv run python fit/prepare_map.py            # writes configs/communities/jackson_map.npz

Needs these files under ``cache/downloads`` (not committed; docs/teton_county.md has the links):

* ``elevation/USGS_1_n44w111.tif``: USGS 3DEP, 1 arc-second
* ``fuels/LF2024_FBFM40_jackson.tif``: LANDFIRE 2024 fuel models, 30 m, a 30 km clip
* ``roads/tl_2024_56039_roads.zip``: US Census TIGER/Line 2024
* ``buildings/Wyoming.geojson.zip``: Microsoft building footprints (ODbL)

The grid is UTM zone 12N, north up, centred on Jackson's town square.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
import struct
import zipfile
from pathlib import Path

import networkx as nx
import numpy as np
from PIL import Image
from scipy import ndimage

from gye_abm.config import FUEL_NAMES
from gye_abm.world.landscape import line_cells_4

ROOT = Path(__file__).resolve().parents[1]
CENTRE = (-110.7624, 43.4799)  # town square, lon/lat
SIZE, CELL = 200, 50.0
HOME_M2 = (60.0, 800.0)  # smaller is a shed or garage, larger is not a house
HIGHWAY = {"S1100", "S1200"}
LOCAL = {"S1400", "S1640", "S1740"}  # streets, service drives, private roads; no tracks or alleys

# GRS80
A, F = 6378137.0, 1 / 298.257222101
E2 = 2 * F - F * F


def utm12(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ep = E2 / (1 - E2)
    lam, phi = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    s, c, t = np.sin(phi), np.cos(phi), np.tan(phi)
    n = A / np.sqrt(1 - E2 * s * s)
    tt, cc, a = t * t, ep * c * c, (lam - np.radians(-111.0)) * c
    m = A * (
        (1 - E2 / 4 - 3 * E2**2 / 64 - 5 * E2**3 / 256) * phi
        - (3 * E2 / 8 + 3 * E2**2 / 32 + 45 * E2**3 / 1024) * np.sin(2 * phi)
        + (15 * E2**2 / 256 + 45 * E2**3 / 1024) * np.sin(4 * phi)
        - (35 * E2**3 / 3072) * np.sin(6 * phi)
    )
    x = n * (
        a + (1 - tt + cc) * a**3 / 6 + (5 - 18 * tt + tt * tt + 72 * cc - 58 * ep) * a**5 / 120
    )
    y = m + n * t * (
        a * a / 2
        + (5 - tt + 9 * cc + 4 * cc * cc) * a**4 / 24
        + (61 - 58 * tt + tt * tt + 600 * cc - 330 * ep) * a**6 / 720
    )
    return 0.9996 * x + 500_000, 0.9996 * y


def lonlat(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of :func:`utm12` by a few Newton steps (the area is small and flat enough)."""
    lon, lat = np.full(x.shape, CENTRE[0]), np.full(x.shape, CENTRE[1])
    for _ in range(6):
        u, v = utm12(lon, lat)
        lat = lat + (y - v) / 111_100
        lon = lon + (x - u) / (111_320 * np.cos(np.radians(lat)))
    return lon, lat


def albers(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """EPSG:5070, LANDFIRE's projection."""
    e = np.sqrt(E2)

    def q(p: np.ndarray | float) -> np.ndarray:
        s = np.sin(p)
        return np.asarray(
            (1 - E2) * (s / (1 - E2 * s * s) - np.log((1 - e * s) / (1 + e * s)) / (2 * e))
        )

    def m(p: float) -> float:
        return float(np.cos(p) / np.sqrt(1 - E2 * np.sin(p) ** 2))

    p1, p2, p0 = np.radians([29.5, 45.5, 23.0])
    n = (m(p1) ** 2 - m(p2) ** 2) / (q(p2) - q(p1))
    c = m(p1) ** 2 + n * q(p1)
    r, r0 = (A * np.sqrt(c - n * q(p)) / n for p in (np.radians(lat), p0))
    th = n * np.radians(lon + 96.0)
    return r * np.sin(th), r0 - r * np.cos(th)


class Grid:
    def __init__(self) -> None:
        cx, cy = (float(v) for v in utm12(np.array(CENTRE[0]), np.array(CENTRE[1])))
        half = SIZE * CELL / 2
        self.west, self.north = round(cx / CELL) * CELL - half, round(cy / CELL) * CELL + half

    def cell(self, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y = utm12(lon, lat)
        return (
            np.floor((self.north - y) / CELL).astype(int),
            np.floor((x - self.west) / CELL).astype(int),
        )

    def centres(self) -> tuple[np.ndarray, np.ndarray]:
        i = (np.arange(SIZE) + 0.5) * CELL
        x, y = np.meshgrid(self.west + i, self.north - i)
        return lonlat(x, y)


def inside(r: np.ndarray, c: np.ndarray) -> np.ndarray:
    return (r >= 0) & (r < SIZE) & (c >= 0) & (c < SIZE)


def _tiff(path: Path) -> tuple[np.ndarray, tuple[float, ...], tuple[float, ...]]:
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(path)
    tags = im.tag_v2  # type: ignore[attr-defined]
    return np.asarray(im), tuple(tags[33922]), tuple(tags[33550])


def elevation(d: Path, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    z, tie, px = _tiff(d / "elevation" / "USGS_1_n44w111.tif")
    rc = [(tie[4] - lat) / px[1] - 0.5, (lon - tie[3]) / px[0] - 0.5]
    return np.asarray(ndimage.map_coordinates(z, rc, order=1), np.float32).round(1)


def fuel_class(code: np.ndarray) -> np.ndarray:
    """Scott & Burgan fuel models -> the model's six classes. Coarse: they describe what carries
    a surface fire, not which trees grow there."""
    out = np.full(code.shape, FUEL_NAMES.index("nonburnable"), np.int8)
    for lo, hi, name in (
        (91, 91, "developed"),
        (101, 109, "grass"),
        (121, 149, "sagebrush"),  # grass-shrub and shrub
        (161, 164, "mixed_conifer"),  # timber with a light to moderate understory
        (165, 165, "lodgepole"),  # dense timber and shrub, the fastest timber fuel here
        (181, 189, "mixed_conifer"),  # timber litter
    ):
        out[(code >= lo) & (code <= hi)] = FUEL_NAMES.index(name)
    return out


def fuels(d: Path, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    code, tie, px = _tiff(d / "fuels" / "LF2024_FBFM40_jackson.tif")
    x, y = albers(lon, lat)
    r = np.floor((tie[4] - y) / px[1]).astype(int)
    c = np.floor((x - tie[3]) / px[0]).astype(int)
    return fuel_class(code[r, c])


def buildings(d: Path, g: Grid) -> tuple[np.ndarray, np.ndarray]:
    """(home-sized buildings, larger buildings) per cell."""
    text = zipfile.ZipFile(d / "buildings" / "Wyoming.geojson.zip").read("Wyoming.geojson").decode()
    homes, large = np.zeros((SIZE, SIZE), np.int16), np.zeros((SIZE, SIZE), np.int16)
    for m in re.finditer(r'"coordinates":\[\[(.*?)\]\]\]?', text):
        ring = m.group(1)
        # skip the rest of the state without parsing it
        if abs(float(ring[: ring.index(",")].strip("[ ")) - CENTRE[0]) > 0.1:
            continue
        p = np.array(re.findall(r"(-?\d+\.\d+),(-?\d+\.\d+)", ring), float)
        if len(p) < 4 or abs(p[0, 1] - CENTRE[1]) > 0.1:
            continue
        x, y = utm12(p[:, 0], p[:, 1])
        x, y = x - x[0], y - y[0]
        area = 0.5 * abs(float(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1])))
        r, c = g.cell(p[:-1, 0].mean(keepdims=True), p[:-1, 1].mean(keepdims=True))
        if not inside(r, c)[0] or area < HOME_M2[0]:
            continue
        (homes if area < HOME_M2[1] else large)[r[0], c[0]] += 1
    return homes, large


def off_road(count: np.ndarray, road: np.ndarray) -> np.ndarray:
    """Move buildings in road cells to the nearest cell without a road. A 50 m cell often holds
    both, and the model lets a cell be one or the other."""
    _, (ir, ic) = ndimage.distance_transform_edt(road > 0, return_indices=True)
    out = np.zeros_like(count)
    np.add.at(out, (ir, ic), count)
    return out


def _lines(path: Path) -> list[tuple[str, np.ndarray]]:
    """(road class, lon/lat points) per line in a TIGER shapefile."""
    z = zipfile.ZipFile(path)
    stem = path.stem
    dbf, shp = z.read(f"{stem}.dbf"), z.read(f"{stem}.shp")
    n, head, width = struct.unpack("<IHH", dbf[4:12])
    at, o, skip = 0, 32, 1
    size = 0
    while dbf[o] != 13:
        if dbf[o : o + 11].split(b"\0")[0] == b"MTFCC":
            at, size = skip, dbf[o + 16]
        skip += dbf[o + 16]
        o += 32
    kinds = [dbf[head + i * width + at :][:size].decode().strip() for i in range(n)]
    out, o = [], 100
    for kind in kinds:
        length = struct.unpack(">I", shp[o + 4 : o + 8])[0] * 2
        b = shp[o + 8 : o + 8 + length]
        parts, points = struct.unpack("<II", b[36:44])
        starts = [*struct.unpack(f"<{parts}I", b[44 : 44 + 4 * parts]), points]
        p = np.frombuffer(b, "<f8", points * 2, 44 + 4 * parts).reshape(-1, 2)
        out += [(kind, p[i:j]) for i, j in itertools.pairwise(starts)]
        o += 8 + length
    return out


def roads(d: Path, g: Grid) -> np.ndarray:
    """0 none, 1 local, 2 highway."""
    road = np.zeros((SIZE, SIZE), np.int8)
    for kind, p in _lines(d / "roads" / "tl_2024_56039_roads.zip"):
        level = 2 if kind in HIGHWAY else 1 if kind in LOCAL else 0
        if not level:
            continue
        r, c = g.cell(p[:, 0], p[:, 1])
        for i in range(len(r) - 1):
            if inside(r[i : i + 2], c[i : i + 2]).any():
                for a, b in line_cells_4((int(r[i]), int(c[i])), (int(r[i + 1]), int(c[i + 1]))):
                    if 0 <= a < SIZE and 0 <= b < SIZE:
                        road[a, b] = max(road[a, b], level)
    return road


def highway_exits(road: np.ndarray) -> list[list[tuple[int, int]]]:
    """Shortest highway path from the town square to each place a highway leaves the map."""
    g = nx.Graph()
    cells = {(int(r), int(c)) for r, c in np.argwhere(road == 2)}
    for r, c in cells:
        g.add_node((r, c))
        g.add_edges_from(((r, c), q) for q in ((r + 1, c), (r, c + 1)) if q in cells)
    mid = SIZE / 2
    start = min(cells, key=lambda q: (abs(q[0] - mid) + abs(q[1] - mid), q))
    last = SIZE - 1
    edge = [q for q in sorted(cells) if q[0] in (0, last) or q[1] in (0, last)]
    paths: list[list[tuple[int, int]]] = []
    for q in sorted(edge, key=lambda q: nx.shortest_path_length(g, start, q)):
        # one exit per road: skip edge cells next to an exit already found
        if all(abs(q[0] - p[-1][0]) + abs(q[1] - p[-1][1]) > 10 for p in paths):
            paths.append([(int(r), int(c)) for r, c in nx.shortest_path(g, start, q)])
    return paths


def town_mask(buildings_: np.ndarray) -> np.ndarray:
    """Where buildings are dense: at least one per four cells over 350 m, gaps closed."""
    dense = ndimage.uniform_filter(buildings_.astype(float), 7, mode="constant") >= 0.25
    return np.asarray(ndimage.binary_closing(dense, iterations=2) | dense)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=ROOT / "cache" / "downloads")
    ap.add_argument("--out", type=Path, default=ROOT / "configs/communities/jackson_map.npz")
    a = ap.parse_args()
    g = Grid()
    lon, lat = g.centres()
    homes, large = buildings(a.src, g)
    road = roads(a.src, g)
    town = town_mask(homes + large)
    homes, large = off_road(homes, road), off_road(large, road)
    paths = highway_exits(road)
    files = sorted(p for p in a.src.glob("*/*") if p.suffix in {".tif", ".zip"})
    meta = {
        "place": "Jackson, Wyoming",
        "crs": "UTM zone 12N, GRS80",
        "west": g.west,
        "north": g.north,
        "cell_m": CELL,
        "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in files},
    }
    np.savez_compressed(
        a.out,
        elevation=elevation(a.src, lon, lat),
        fuel=fuels(a.src, lon, lat),
        road=road,
        homes=homes,
        large=large,
        town=town,
        exit_cells=np.array([q for p in paths for q in p], np.int16),
        exit_lengths=np.array([len(p) for p in paths], np.int32),
        meta=np.array(json.dumps(meta, sort_keys=True)),
    )
    print(json.dumps(meta, indent=2))
    print("homes", int(homes.sum()), "in", int((homes > 0).sum()), "cells; large", int(large.sum()))
    print("exits", [p[-1] for p in paths], "road cells", int((road > 0).sum()))
    print(a.out.name, hashlib.sha256(a.out.read_bytes()).hexdigest()[:16], a.out.stat().st_size)


if __name__ == "__main__":
    main()
