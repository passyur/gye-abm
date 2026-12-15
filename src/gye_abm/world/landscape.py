"""Procedural GYE-flavoured landscapes.

Three templates share one builder: a terrain function, a main road polyline,
optional side roads, and town blocks. Setting ``landscape.map_file`` uses a real
place instead (``fit/prepare_map.py`` makes the file). The output is a
:class:`Landscape` holding raster layers plus a road graph. Same (config, seed)
-> same landscape.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

from gye_abm.config import FUEL_NAMES, FireConfig, LandscapeConfig
from gye_abm.world.roads import RoadNetwork, build_road_network

log = logging.getLogger(__name__)

FUEL = {name: i for i, name in enumerate(FUEL_NAMES)}
OWNER_FEDERAL, OWNER_PRIVATE, OWNER_DEVELOPED = 0, 1, 2
OWNER_NAMES = ("federal", "private", "developed")
KIND_RESIDENCE, KIND_LODGING = 0, 1

Cell = tuple[int, int]


@dataclass
class Landscape:
    template: str
    seed: int
    cell_size_m: float
    fuel: np.ndarray  # int8, index into FUEL_NAMES
    moisture_offset: np.ndarray  # float32, added to the weather preset's moisture
    elevation: np.ndarray  # float32, metres
    owner: np.ndarray  # int8: federal / private / developed
    road: np.ndarray  # bool
    structure_id: np.ndarray  # int32, -1 where no structure
    struct_rc: np.ndarray  # (n_struct, 2) int
    struct_kind: np.ndarray  # (n_struct,) int8
    campsites: np.ndarray  # (n_campsites, 2) int
    roads: RoadNetwork
    cell_risk: np.ndarray  # float32 in [0, 1], static hazard used by the insurer
    dist_to_developed: np.ndarray = field(repr=False)  # float32, cells

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.fuel.shape[0]), int(self.fuel.shape[1]))

    @property
    def n_structures(self) -> int:
        return int(self.struct_rc.shape[0])

    def slope_deg(self) -> np.ndarray:
        gy, gx = np.gradient(self.elevation.astype(np.float64), self.cell_size_m)
        return np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        for arr in (
            self.fuel,
            self.moisture_offset,
            self.elevation,
            self.owner,
            self.road,
            self.structure_id,
            self.struct_rc,
            self.struct_kind,
            self.campsites,
        ):
            h.update(np.ascontiguousarray(arr).tobytes())
        h.update(repr(sorted(self.roads.graph.edges(data="capacity"))).encode())
        return h.hexdigest()[:16]


# ----------------------------------------------------------------- raster helpers


def smooth_noise(rng: np.random.Generator, shape: tuple[int, int], sigma: float) -> np.ndarray:
    z = ndimage.gaussian_filter(rng.standard_normal(shape), sigma=sigma, mode="reflect")
    z -= z.mean()
    sd = z.std()
    return z / sd if sd > 0 else z


def line_cells_4(a: Cell, b: Cell) -> list[Cell]:
    """4-connected raster line from a to b (inclusive)."""
    (r0, c0), (r1, c1) = a, b
    cells = [(r0, c0)]
    r, c = r0, c0
    n = max(abs(r1 - r0), abs(c1 - c0))
    for i in range(1, n + 1):
        tr = round(r0 + (r1 - r0) * i / n)
        tc = round(c0 + (c1 - c0) * i / n)
        if tr != r and tc != c:
            cells.append((tr, c))  # step vertically first to stay 4-connected
        r, c = tr, tc
        cells.append((r, c))
    return cells


def polyline_cells(points: Sequence[Cell]) -> list[Cell]:
    out: list[Cell] = []
    for a, b in itertools.pairwise(points):
        seg = line_cells_4(a, b)
        out.extend(seg if not out else seg[1:])
    return out


def _clip(cells: list[Cell], shape: tuple[int, int]) -> list[Cell]:
    R, C = shape
    return [(r, c) for r, c in cells if 0 <= r < R and 0 <= c < C]


@dataclass
class _Plan:
    """What a template contributes before the shared builder runs."""

    elevation: np.ndarray
    floor_mask: np.ndarray  # valley floor / private band
    park_mask: np.ndarray  # extra-dense federal forest (park)
    exit_roads: list[list[Cell]]  # each ends on the grid border; first is the primary exit
    other_roads: list[list[Cell]]
    town_boxes: list[tuple[int, int, int, int]]  # r0, r1, c0, c1 (inclusive-exclusive)
    inholding_band: np.ndarray  # cells where scattered private homes may sit
    camp_zone: np.ndarray  # cells where campgrounds may sit


# ------------------------------------------------------------------- templates


def _valley_town(cfg: LandscapeConfig, rng: np.random.Generator) -> _Plan:
    R, C = cfg.rows, cfg.cols
    rows = np.arange(R)[:, None]
    cols = np.arange(C)[None, :]
    centre = R / 2 + 0.06 * R * np.sin(2 * np.pi * cols / C + rng.uniform(0, 2 * np.pi))
    d = np.abs(rows - centre) / (R / 2)
    elev = cfg.elevation_relief_m * np.clip(d, 0, 1) ** 1.4
    elev = elev + 0.12 * cfg.elevation_relief_m * smooth_noise(
        rng, (R, C), cfg.noise_smoothing_cells
    )
    floor = np.abs(rows - centre) < 0.08 * R
    centre_r = [round(float(centre[0, c])) for c in range(C)]
    mid = C // 2
    hw_east = [(centre_r[c], c) for c in range(mid, C, 4)] + [(centre_r[C - 1], C - 1)]
    hw_west = [(centre_r[c], c) for c in range(mid, -1, -4)] + [(centre_r[0], 0)]
    exits = [polyline_cells(hw_east)]
    others: list[list[Cell]] = []
    if cfg.n_exits >= 2:
        exits.append(polyline_cells(hw_west))
    else:
        others.append(polyline_cells(hw_west[: len(hw_west) // 3]))
    if cfg.n_exits >= 3:  # canyon road north out of town
        c = mid + C // 10
        pts = [(centre_r[c], c), (int(R * 0.3), c + C // 20), (0, c + C // 15)]
        exits.append(polyline_cells(pts))
    town_h, town_w = int(0.12 * R), int(0.25 * C)
    tr = centre_r[mid]
    town = [(tr - town_h // 2, tr + town_h // 2, mid - town_w // 2, mid + town_w // 2)]
    camp = (~floor) & (np.abs(rows - centre) < 0.16 * R)
    return _Plan(elev, floor, np.zeros((R, C), bool), exits, others, town, floor, camp)


def _resort_corridor(cfg: LandscapeConfig, rng: np.random.Generator) -> _Plan:
    R, C = cfg.rows, cfg.cols
    rows = np.arange(R)[:, None]
    cols = np.arange(C)[None, :]
    # A diagonal corridor rising from SW to NE through continuous forest.
    centre = R * 0.75 - 0.5 * R * cols / C + 0.04 * R * np.sin(4 * np.pi * cols / C)
    d = np.abs(rows - centre) / (R / 2)
    elev = (
        cfg.elevation_relief_m * 0.6 * np.clip(d, 0, 1) ** 1.2
        + 0.4 * cfg.elevation_relief_m * cols / C
        + 0.15 * cfg.elevation_relief_m * smooth_noise(rng, (R, C), cfg.noise_smoothing_cells)
    )
    floor = np.abs(rows - centre) < 0.05 * R
    centre_r = [round(float(centre[0, c])) for c in range(C)]
    road_all = [(centre_r[c], c) for c in range(0, C, 4)] + [(centre_r[C - 1], C - 1)]
    mid_idx = len(road_all) // 2
    east = polyline_cells(road_all[mid_idx:])
    west = polyline_cells(road_all[: mid_idx + 1][::-1])
    exits = [east]
    others: list[list[Cell]] = []
    if cfg.n_exits >= 2:
        exits.append(west)
    else:
        others.append(west[: len(west) // 2])
    if cfg.n_exits >= 3:
        c = int(C * 0.35)
        exits.append(
            polyline_cells([(centre_r[c], c), (int(R * 0.98), c - C // 20), (R - 1, c - C // 15)])
        )
    towns = []
    for frac in (0.25, 0.5, 0.75):
        c = int(C * frac)
        r = centre_r[c]
        h, w = int(0.07 * R), int(0.12 * C)
        towns.append((r - h // 2, r + h // 2, c - w // 2, c + w // 2))
    band = np.abs(rows - centre) < 0.09 * R
    camp = (~floor) & band
    return _Plan(elev, floor, np.zeros((R, C), bool), exits, others, towns, band, camp)


def _park_edge(cfg: LandscapeConfig, rng: np.random.Generator) -> _Plan:
    R, C = cfg.rows, cfg.cols
    rows = np.arange(R)[:, None]
    cols = np.arange(C)[None, :]
    boundary = int(C * 0.55)
    elev = (
        cfg.elevation_relief_m * np.clip((boundary - cols) / boundary, 0, 1) ** 1.1
        + 0.15 * cfg.elevation_relief_m * smooth_noise(rng, (R, C), cfg.noise_smoothing_cells)
        + 0.1 * cfg.elevation_relief_m * np.abs(rows - R / 2) / R
    )
    park = np.broadcast_to(cols < boundary, (R, C)).copy()
    floor = (~park) & (np.abs(rows - R / 2) < 0.15 * R)
    rmid = R // 2
    town_c = boundary + int(0.12 * C)
    east = polyline_cells([(rmid, town_c), (rmid + 3, int(C * 0.85)), (rmid, C - 1)])
    park_road = polyline_cells(
        [
            (rmid, town_c),
            (rmid, boundary),
            (int(R * 0.4), int(C * 0.3)),
            (int(R * 0.2), int(C * 0.2)),
        ]
    )
    exits = [east]
    others: list[list[Cell]] = []
    if cfg.n_exits >= 2:
        park_road = (
            park_road + polyline_cells([(int(R * 0.2), int(C * 0.2)), (0, int(C * 0.22))])[1:]
        )
        exits.append(park_road)
    else:
        others.append(park_road)
    if cfg.n_exits >= 3:
        exits.append(
            polyline_cells([(rmid, town_c), (int(R * 0.8), town_c + 4), (R - 1, town_c + 8)])
        )
    h, w = int(0.14 * R), int(0.2 * C)
    towns = [(rmid - h // 2, rmid + h // 2, town_c - w // 2, town_c + w // 2)]
    camp = park & (np.abs(cols - boundary) < 0.35 * C)
    return _Plan(elev, floor, park, exits, others, towns, floor, camp)


TEMPLATES: dict[str, Callable[[LandscapeConfig, np.random.Generator], _Plan]] = {
    "valley_town": _valley_town,
    "resort_corridor": _resort_corridor,
    "park_edge_campground": _park_edge,
}


# ---------------------------------------------------------------------- builder


def generate_landscape(cfg: LandscapeConfig, fire: FireConfig, seed: int) -> Landscape:
    """Build a landscape from ``cfg.template``, or load ``cfg.map_file``. Deterministic."""
    if cfg.map_file:
        return _from_map(cfg, fire, seed)
    if cfg.template not in TEMPLATES:
        raise ValueError(f"unknown template {cfg.template!r}; choose from {sorted(TEMPLATES)}")
    rng = np.random.default_rng(np.random.SeedSequence(entropy=seed, spawn_key=(1,)))
    R, C = cfg.rows, cfg.cols
    plan = TEMPLATES[cfg.template](cfg, rng)
    elev = plan.elevation.astype(np.float32)

    # ---- fuels from terrain position plus patch noise
    rel = (elev - elev.min()) / max(float(np.ptp(elev)), 1e-6)
    patch = smooth_noise(rng, (R, C), 3.0)
    fuel = np.full((R, C), FUEL["lodgepole"], np.int8)
    fuel[(rel > 0.45) & (patch > -0.3)] = FUEL["mixed_conifer"]
    fuel[(rel < 0.45) & (patch > 1.2)] = FUEL["sagebrush"]  # openings in the forest
    fuel[rel > 0.93] = FUEL["nonburnable"]  # rock above treeline
    floor = plan.floor_mask
    fuel[floor] = np.where(patch[floor] > 0, FUEL["sagebrush"], FUEL["grass"]).astype(np.int8)
    if plan.park_mask.any():  # dense continuous lodgepole in the park
        pm = plan.park_mask & (rel <= 0.93)
        fuel[pm & (patch > -1.0)] = FUEL["lodgepole"]

    owner = np.full((R, C), OWNER_FEDERAL, np.int8)
    owner[floor] = OWNER_PRIVATE

    # ---- roads
    road = np.zeros((R, C), bool)
    exit_paths = [_clip(p, (R, C)) for p in plan.exit_roads]
    other_paths = [_clip(p, (R, C)) for p in plan.other_roads]
    highway_cells: set[Cell] = set()
    for p in exit_paths + other_paths:
        for rc in p:
            road[rc] = True
            highway_cells.add(rc)

    town = np.zeros((R, C), bool)
    for r0, r1, c0, c1 in plan.town_boxes:
        r0, r1, c0, c1 = max(r0, 1), min(r1, R - 1), max(c0, 1), min(c1, C - 1)
        town[r0:r1, c0:c1] = True
        for r in range(r0, r1, 4):  # local street grid
            road[r, c0:c1] = True
        for c in range(c0, c1, 5):
            road[r0:r1, c] = True
    owner[town] = OWNER_DEVELOPED
    fuel[town] = FUEL["developed"]

    # ---- structures. Lodging first (town cells by the highway), then residences:
    # mostly in town, the rest as private inholdings along the valley floor.
    near_road = ndimage.binary_dilation(road, iterations=2)
    hw = np.zeros((R, C), bool)
    for rc in highway_cells:
        hw[rc] = True
    lodge_cands = np.argwhere(town & ~road & ndimage.binary_dilation(hw, iterations=2))
    if len(lodge_cands) < cfg.n_lodging:
        lodge_cands = np.argwhere(town & ~road)
    n_lodge = min(cfg.n_lodging, len(lodge_cands))
    if n_lodge < cfg.n_lodging:
        log.warning("only room for %d of %d lodging structures", n_lodge, cfg.n_lodging)
    lodging = lodge_cands[rng.choice(len(lodge_cands), n_lodge, replace=False)]
    used = np.zeros((R, C), bool)
    used[lodging[:, 0], lodging[:, 1]] = True

    town_cands = np.argwhere(town & ~road & near_road & ~used)
    hold_cands = np.argwhere(
        plan.inholding_band & ~town & ~road & near_road & (fuel != FUEL["nonburnable"])
    )
    n_res = cfg.n_residences
    n_town = min(len(town_cands), round(0.75 * n_res))
    n_hold = min(len(hold_cands), n_res - n_town)
    if n_town + n_hold < n_res:  # top up from town if inholdings are short
        n_town = min(len(town_cands), n_res - n_hold)
    if n_town + n_hold < n_res:
        log.warning("only room for %d of %d residences", n_town + n_hold, n_res)
    res_town = town_cands[rng.choice(len(town_cands), n_town, replace=False)]
    res_hold = (
        hold_cands[rng.choice(len(hold_cands), n_hold, replace=False)]
        if n_hold
        else np.empty((0, 2), int)
    )
    residences = np.vstack([res_town, res_hold])
    used[residences[:, 0], residences[:, 1]] = True

    return _finish(
        cfg,
        fire,
        seed,
        rng,
        fuel=fuel,
        elev=elev,
        owner=owner,
        road=road,
        town=town,
        residences=residences,
        private=res_hold,
        lodging=lodging,
        used=used,
        camp_zone=plan.camp_zone,
        exit_paths=exit_paths,
        highway_cells=highway_cells,
    )


def _finish(
    cfg: LandscapeConfig,
    fire: FireConfig,
    seed: int,
    rng: np.random.Generator,
    *,
    fuel: np.ndarray,
    elev: np.ndarray,
    owner: np.ndarray,
    road: np.ndarray,
    town: np.ndarray,
    residences: np.ndarray,
    private: np.ndarray,  # residences outside town, whose cells become private land
    lodging: np.ndarray,
    used: np.ndarray,
    camp_zone: np.ndarray,
    exit_paths: list[list[Cell]],
    highway_cells: set[Cell],
) -> Landscape:
    """What made-up and real land share: campgrounds, moisture, road graph and hazard."""
    R, C = cfg.rows, cfg.cols
    rel = (elev - elev.min()) / max(float(np.ptp(elev)), 1e-6)
    struct_rc = np.vstack([residences, lodging]).astype(np.int64)
    struct_kind = np.array(
        [KIND_RESIDENCE] * len(residences) + [KIND_LODGING] * len(lodging), np.int8
    )
    structure_id = np.full((R, C), -1, np.int32)
    structure_id[struct_rc[:, 0], struct_rc[:, 1]] = np.arange(len(struct_rc), dtype=np.int32)
    fuel[struct_rc[:, 0], struct_rc[:, 1]] = FUEL["developed"]
    if len(private):
        owner[private[:, 0], private[:, 1]] = OWNER_PRIVATE

    # campgrounds: 2-3 clusters in forest near a road outside town
    campsites = _place_campgrounds(cfg, rng, camp_zone & ~town & ~road, road, used)
    fuel[road] = FUEL["grass"]  # verges; FireConfig.road_factor damps spread on roads

    # ---- moisture: fuel offset plus mild spatial noise (wetter at elevation)
    offs = np.array([fire.fuels[n].moisture_offset for n in FUEL_NAMES], np.float32)
    moisture = offs[fuel] + 0.01 * smooth_noise(rng, (R, C), 4.0) + 0.02 * rel
    moisture = moisture.astype(np.float32)

    # ---- road graph
    roads = build_road_network(
        road,
        exit_paths=exit_paths,
        highway_cells=highway_cells,
        town=town,
        cfg=cfg,
        rng=rng,
    )

    # ---- static hazard for the insurer
    burnable = np.isin(
        fuel, [FUEL["lodgepole"], FUEL["mixed_conifer"], FUEL["sagebrush"], FUEL["grass"]]
    )
    density = ndimage.uniform_filter(burnable.astype(np.float32), size=11, mode="nearest")
    gy, gx = np.gradient(elev.astype(np.float64), cfg.cell_size_m)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    risk = np.clip(density * (0.7 + 0.3 * np.clip(slope / 25.0, 0, 1)), 0, 1).astype(np.float32)

    dist_dev = ndimage.distance_transform_edt(~(town | (structure_id >= 0))).astype(np.float32)

    return Landscape(
        template=cfg.template,
        seed=seed,
        cell_size_m=cfg.cell_size_m,
        fuel=fuel,
        moisture_offset=moisture,
        elevation=elev,
        owner=owner,
        road=road,
        structure_id=structure_id,
        struct_rc=struct_rc,
        struct_kind=struct_kind,
        campsites=campsites,
        roads=roads,
        cell_risk=risk,
        dist_to_developed=dist_dev,
    )


_MAP_CACHE_LIMIT = 8
_MAP_CACHE: dict[tuple[str, int, int], dict[str, np.ndarray]] = {}


def _load_map_arrays(map_file: str) -> dict[str, np.ndarray]:
    path = Path(map_file).resolve()
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    cached = _MAP_CACHE.get(key)
    if cached is not None:
        return cached
    with np.load(path, allow_pickle=False) as z:
        m = {k: np.array(z[k], copy=True) for k in z.files}
    for arr in m.values():
        arr.flags.writeable = False
    if len(_MAP_CACHE) >= _MAP_CACHE_LIMIT:
        _MAP_CACHE.clear()
    _MAP_CACHE[key] = m
    return m


def _from_map(cfg: LandscapeConfig, fire: FireConfig, seed: int) -> Landscape:
    """A real place. Terrain, fuels, roads and building sites come from the file; the seed picks
    which building sites are used (when there are more than asked for), campgrounds, bottlenecks
    and the small moisture noise."""
    assert cfg.map_file is not None
    rng = np.random.default_rng(np.random.SeedSequence(entropy=seed, spawn_key=(1,)))
    m = _load_map_arrays(cfg.map_file)
    cell = float(json.loads(str(m["meta"]))["cell_m"])
    if m["fuel"].shape != (cfg.rows, cfg.cols) or cell != cfg.cell_size_m:
        raise ValueError(
            f"{cfg.map_file} is {m['fuel'].shape} cells of {cell} m; landscape asks for "
            f"{(cfg.rows, cfg.cols)} of {cfg.cell_size_m} m"
        )
    if cfg.n_exits > len(m["exit_lengths"]):
        raise ValueError(f"{cfg.map_file} has only {len(m['exit_lengths'])} exits")
    fuel, elev, town = m["fuel"].copy(), m["elevation"], m["town"]
    road, highway = m["road"] > 0, m["road"] == 2
    ends = np.cumsum(m["exit_lengths"])
    paths = [[(int(r), int(c)) for r, c in p] for p in np.split(m["exit_cells"], ends[:-1])]

    # lodging: the largest buildings are the candidates, those in town by the highway first
    large = m["large"] > 0
    by_road = large & town & ndimage.binary_dilation(highway, iterations=3)
    order = [np.argwhere(q) for q in (by_road, large & town & ~by_road, large & ~town)]
    sites = np.vstack([q[rng.permutation(len(q))] for q in order])
    lodging = sites[: cfg.n_lodging]
    if len(lodging) < cfg.n_lodging:
        log.warning("only %d of %d lodging sites on the map", len(lodging), cfg.n_lodging)
    used = np.zeros(fuel.shape, bool)
    used[lodging[:, 0], lodging[:, 1]] = True

    homes = np.argwhere((m["homes"] > 0) & ~used)
    if cfg.n_residences < len(homes):
        w = m["homes"][homes[:, 0], homes[:, 1]].astype(float)
        pick = rng.choice(len(homes), cfg.n_residences, replace=False, p=w / w.sum())
        homes = homes[np.sort(pick)]
    elif cfg.n_residences > len(homes):
        log.warning("only %d of %d home sites on the map", len(homes), cfg.n_residences)
    used[homes[:, 0], homes[:, 1]] = True

    # no ownership map: land within 250 m of a home counts as private, the rest as federal
    near_home = ndimage.binary_dilation(m["homes"] > 0, iterations=5)
    owner = np.where(near_home, OWNER_PRIVATE, OWNER_FEDERAL).astype(np.int8)
    owner[town] = OWNER_DEVELOPED
    forest = np.isin(fuel, [FUEL["lodgepole"], FUEL["mixed_conifer"]])
    return _finish(
        cfg,
        fire,
        seed,
        rng,
        fuel=fuel,
        elev=elev,
        owner=owner,
        road=road,
        town=town,
        residences=homes,
        private=homes[~town[homes[:, 0], homes[:, 1]]],
        lodging=lodging,
        used=used,
        camp_zone=forest & ~near_home,
        exit_paths=paths[: cfg.n_exits],
        highway_cells={(int(r), int(c)) for r, c in np.argwhere(highway)},
    )


def _place_campgrounds(
    cfg: LandscapeConfig,
    rng: np.random.Generator,
    zone: np.ndarray,
    road: np.ndarray,
    used: np.ndarray,
) -> np.ndarray:
    if cfg.n_campsites == 0:
        return np.empty((0, 2), np.int64)
    near = zone & ndimage.binary_dilation(road, iterations=3) & ~used
    cands = np.argwhere(near)
    if len(cands) == 0:
        return np.empty((0, 2), np.int64)
    n_groups = 3 if cfg.n_campsites >= 9 else 1
    centres = cands[rng.choice(len(cands), n_groups, replace=False)]
    per = int(np.ceil(cfg.n_campsites / n_groups))
    sites: list[np.ndarray] = []
    taken: set[tuple[int, int]] = set()
    for cen in centres:
        d = np.abs(cands - cen).sum(axis=1)
        order = np.argsort(d, kind="stable")
        k = 0
        for i in order:
            rc = (int(cands[i, 0]), int(cands[i, 1]))
            if rc in taken:
                continue
            taken.add(rc)
            sites.append(cands[i])
            k += 1
            if k >= per:
                break
    return np.array(sites[: cfg.n_campsites], np.int64)
