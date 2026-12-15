from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from gye_abm.config import load_config
from gye_abm.world.fire import BURNING, UNBURNED, CAFireModel, mitigation_multiplier
from gye_abm.world.landscape import FUEL, generate_landscape
from gye_abm.world.render import simulate_frames, write_gif
from gye_abm.world.roads import RoadNetwork
from gye_abm.world.traffic import Traffic
from tests.conftest import CONFIGS, SMALL, small_config

TEMPLATES = ["valley_town", "resort_corridor", "park_edge_campground"]


@pytest.mark.parametrize("template", TEMPLATES)
def test_same_seed_same_landscape(template: str) -> None:
    cfg = small_config(f"landscape.template={template}")
    a = generate_landscape(cfg.landscape, cfg.fire, seed=5)
    b = generate_landscape(cfg.landscape, cfg.fire, seed=5)
    c = generate_landscape(cfg.landscape, cfg.fire, seed=6)
    assert a.fingerprint() == b.fingerprint()
    assert a.fingerprint() != c.fingerprint()


@pytest.mark.parametrize("template", TEMPLATES)
@pytest.mark.parametrize("n_exits", [1, 2, 3])
def test_road_network_reaches_exits_on_edges(template: str, n_exits: int) -> None:
    cfg = load_config(overrides=[f"landscape.template={template}", f"landscape.n_exits={n_exits}"])
    land = generate_landscape(cfg.landscape, cfg.fire, seed=0)
    roads = land.roads
    R, C = land.shape
    assert len(roads.exits) == n_exits
    for e in roads.exits:
        r, c = roads.rc(e)
        assert r in (0, R - 1) or c in (0, C - 1)
    # every structure reaches an exit by road
    for r, c in land.struct_rc[:: max(1, land.n_structures // 25)]:
        start = int(roads.nearest_node[r * C + c])
        assert roads.path_to(start, roads.nearest_exit(start))
    kinds = {k for *_, k in roads.graph.edges(data="kind")}
    assert "highway" in kinds
    assert land.n_structures == cfg.landscape.n_residences + cfg.landscape.n_lodging


def test_landscape_has_gye_structure() -> None:
    cfg = load_config()
    land = generate_landscape(cfg.landscape, cfg.fire, seed=0)
    assert (land.owner == 0).mean() > 0.6  # mostly federal
    forest = np.isin(land.fuel, [FUEL["lodgepole"], FUEL["mixed_conifer"]]).mean()
    assert forest > 0.5
    assert np.isin(land.fuel, [FUEL["grass"], FUEL["sagebrush"]]).any()


def _fire(cfg, land, seed: int, ignition=None):  # type: ignore[no-untyped-def]
    fm = CAFireModel(land.fuel, land.elevation, land.cell_size_m, cfg.fire, road=land.road)
    w = cfg.weather_preset
    recept = fm.receptivity(fm.moisture_factor(land.moisture_offset, w))
    ign = ignition or (int(land.struct_rc[0, 0]) + 12, int(land.struct_rc[0, 1]) - 12)
    st = fm.new_state(np.array([ign]), recept, w, np.random.default_rng(seed), wind_dir_deg=45.0)
    for _ in range(60):
        fm.step(st)
    return st


def test_same_seed_identical_fire_perimeter() -> None:
    cfg = small_config("weather=dry")
    land = generate_landscape(cfg.landscape, cfg.fire, seed=1)
    a, b, c = _fire(cfg, land, 11), _fire(cfg, land, 11), _fire(cfg, land, 12)
    assert np.array_equal(a.status, b.status)
    assert np.array_equal(a.ignited_at, b.ignited_at)
    assert not np.array_equal(a.status, c.status)


def test_fire_random_field_consumption_is_state_independent() -> None:
    """Spread draws are fixed-shape, so the stream advances identically no matter
    what burns. This is what keeps fires comparable across backends and policies."""
    cfg = small_config("weather=dry")
    land = generate_landscape(cfg.landscape, cfg.fire, seed=1)
    fm = CAFireModel(land.fuel, land.elevation, land.cell_size_m, cfg.fire, road=land.road)
    w = cfg.weather_preset
    recept = fm.receptivity(fm.moisture_factor(land.moisture_offset, w))
    s1 = fm.new_state(np.array([[40, 40]]), recept, w, np.random.default_rng(3), wind_dir_deg=0.0)
    s2 = fm.new_state(
        np.array([[5, 5]]), recept * 0.2, w, np.random.default_rng(3), wind_dir_deg=0.0
    )
    for _ in range(5):
        fm.step(s1)
        fm.step(s2)
    assert s1.rng.random() == s2.rng.random()


def test_mitigation_lowers_spread_into_structure_cell() -> None:
    """One burning neighbour next to a structure: ignition frequency of the
    structure cell must drop with defensible space and drop further when hardened."""
    cfg = small_config("weather=dry", "fire.ember_p=0")
    land = generate_landscape(cfg.landscape, cfg.fire, seed=2)
    fm = CAFireModel(land.fuel, land.elevation, land.cell_size_m, cfg.fire, road=land.road)
    w = cfg.weather_preset
    s = 0
    r, c = (int(x) for x in land.struct_rc[s])
    n = land.n_structures
    rates = {}
    for label, ds, hard in [
        ("none", 0, False),
        ("basic", 1, False),
        ("full", 2, False),
        ("full+hard", 2, True),
    ]:
        ds_arr = np.zeros(n, np.int8)
        ds_arr[s] = ds
        h = np.zeros(n, bool)
        h[s] = hard
        mit = mitigation_multiplier(land.shape, land.struct_rc, ds_arr, h, cfg.fire)
        recept = fm.receptivity(fm.moisture_factor(land.moisture_offset, w), mit)
        hits = 0
        trials = 600
        g = np.random.default_rng(0)
        for _ in range(trials):
            st = fm.new_state(np.empty((0, 2)), recept, w, g, wind_dir_deg=180.0)
            st.status[r - 1, c] = BURNING  # burning cell directly north, wind blowing south
            st.burn_left[r - 1, c] = 1
            st.substeps = 1
            fm.step(st)
            hits += int(st.status[r, c] != UNBURNED)
        rates[label] = hits / trials
    assert rates["none"] > rates["basic"] > rates["full"] > rates["full+hard"]
    assert rates["none"] > 0.15


def test_fire_gif_renders(tmp_path: Path) -> None:
    cfg = load_config(overrides=[*SMALL, "weather=dry", "event.max_ticks=20"])
    land, frames = simulate_frames(cfg)
    out = write_gif(tmp_path / "fire.gif", land, frames, scale=1)
    assert out.exists() and out.stat().st_size > 1000
    assert len(frames) > 1 and (frames[-1] != 0).sum() > (frames[0] != 0).sum()


def _flat_grass(cfg_over: list[str]) -> tuple[CAFireModel, object]:
    from gye_abm.config import FUEL_NAMES, WeatherPreset

    cfg = load_config(None, cfg_over)
    fuel = np.full((61, 61), FUEL_NAMES.index("grass"), np.int64)
    fm = CAFireModel(fuel, np.zeros((61, 61)), 50.0, cfg.fire)
    w = WeatherPreset(wind_speed_ms=10.0, moisture=0.05, spread_substeps=1, wind_dir_sd_deg=0)
    return fm, w


def test_wind_driven_speed_is_off_by_default_and_rises_with_wind() -> None:
    fm, w = _flat_grass([])
    st = fm.new_state(
        np.array([[30, 30]]), fm.receptivity(np.ones((61, 61))), w, np.random.default_rng(0)
    )
    assert [fm.substeps_now(st) for _ in range(4)] == [1, 1, 1, 1]
    fm, w = _flat_grass(["fire.spread_rate_per_ms=0.25"])
    st = fm.new_state(
        np.array([[30, 30]]), fm.receptivity(np.ones((61, 61))), w, np.random.default_rng(0)
    )
    # 1 + 0.25 x 10 m/s = 3.5 iterations per tick on average, carried between ticks
    assert [fm.substeps_now(st) for _ in range(4)] == [3, 4, 3, 4]
    st.wind_speed = 0.0
    assert fm.substeps_now(st) == 1


def test_wind_driven_speed_burns_further_in_strong_wind() -> None:
    def area(speed: float) -> int:
        fm, w = _flat_grass(["fire.spread_rate_per_ms=0.3"])
        st = fm.new_state(
            np.array([[30, 30]]),
            fm.receptivity(np.full((61, 61), 0.5)),
            w,
            np.random.default_rng(1),
            wind_dir_deg=90.0,
        )
        st.wind_speed = speed
        for _ in range(6):
            fm.step(st)
        return int((st.status != UNBURNED).sum())

    assert area(1.0) < area(12.0)


def _networkx_routes(roads: RoadNetwork, burning: np.ndarray) -> dict[int, list[int]]:
    """The routing the model used before 2026-12-14: networkx on a view without burning nodes."""
    blocked = [n for n in roads.graph.nodes if burning[n]]
    view = nx.restricted_view(roads.graph, blocked, [])
    exits = [e for e in roads.exits if not burning[e]]
    if not exits:
        return {}
    _, paths = nx.multi_source_dijkstra(view, exits)
    return {n: p[::-1] for n, p in paths.items()}


@pytest.mark.parametrize("land_name", [*TEMPLATES, "jackson"])
def test_reroutes_match_networkx_exactly(land_name: str) -> None:
    """The breadth-first rerouting gives networkx's routes, ties included, under many fires."""
    if land_name == "jackson":
        community = CONFIGS / "communities"
        cfg = load_config([community / "teton_county.yaml", community / "jackson.yaml"])
    else:
        cfg = load_config(overrides=[f"landscape.template={land_name}"])
    land = generate_landscape(cfg.landscape, cfg.fire, seed=0)
    roads = land.roads
    R, C = land.shape
    rng = np.random.default_rng(7)
    nodes = np.array(list(roads.graph.nodes))
    for k in range(12):
        burning = np.zeros(R * C, bool)
        if k == 1:
            burning[nodes] = True  # nothing reachable
        elif k == 2:
            burning[roads.exits[0]] = True  # main exit lost
        elif k > 2:
            # a blob of fire around a random cell, sometimes over an exit
            r0, c0 = rng.integers(0, R), rng.integers(0, C)
            rad = rng.integers(3, 40)
            rr, cc = np.ogrid[:R, :C]
            burning = (((rr - r0) ** 2 + (cc - c0) ** 2) <= rad**2).ravel()
        want = _networkx_routes(roads, burning)
        parent = roads.routes_to_exits(burning)
        assert set(parent) == set(want)
        for n in nodes[:: max(1, len(nodes) // 400)].tolist() + roads.exits:
            assert roads.path_from(parent, int(n)) == want.get(int(n), [])


def test_traffic_active_list_stays_in_step_with_vehicles() -> None:
    """Traffic keeps its own list of cars still on the road; it must always equal the cars
    that are not done, through exits, queues, reroutes, entrapment and clear_vehicles()."""
    cfg = small_config()
    land = generate_landscape(cfg.landscape, cfg.fire, seed=3)
    roads = land.roads
    tr = Traffic(roads, cfg.event.vehicle_speed_cells)
    rng = np.random.default_rng(0)
    nodes = np.array(sorted(roads.graph.nodes))
    burning = np.zeros(land.shape[0] * land.shape[1], bool)

    def check() -> None:
        assert tr.active == [v for v in tr.vehicles if not v.done]
        assert tr.has_active == bool(tr.active)

    queued = entrapped = 0
    for ticks in (3, 120):  # clear mid-flight first, then run until the road is empty
        start = int(rng.choice(nodes))
        for i in range(150):  # one jammed origin, so cars queue at edge capacity
            tr.add(i, roads.path_to(start, roads.exits[0]), tick=1)
        for i, s0 in enumerate(rng.choice(nodes, 60).tolist()):
            tr.add(200 + i, roads.path_to(int(s0), roads.exits[i % len(roads.exits)]), tick=1)
        tr.add(999, [], tick=1)  # no route: entrapped at once
        check()
        for tick in range(1, ticks):
            if tick % 3 == 0:  # fire on a few road cells (reroutes) and under some cars
                burning[rng.choice(nodes, 15)] = True
                burning[[v.path[v.pos] for v in tr.active[::7]]] = True
            st = tr.step(tick, burning)
            queued += st.queued
            entrapped += len(st.entrapped)
            check()
        assert tr.has_active == (ticks == 3)
        tr.clear_vehicles()
        check()
        assert tr.vehicles == [] and not tr.has_active
        burning[:] = False
    assert queued and entrapped
