"""Real land from a map file: Jackson, made by fit/prepare_map.py."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest
from pydantic import ValidationError

from fit.prepare_map import albers, fuel_class, highway_exits, lonlat, off_road, utm12
from gye_abm.config import FUEL_NAMES, Config, load_config
from gye_abm.model import GYEModel
from gye_abm.world.landscape import KIND_RESIDENCE, Landscape, generate_landscape
from tests.conftest import CONFIGS

TETON = CONFIGS / "communities" / "teton_county.yaml"
JACKSON = CONFIGS / "communities" / "jackson.yaml"


def jackson(*overrides: str) -> Config:
    return load_config([TETON, JACKSON], list(overrides))


def land(seed: int = 0, *overrides: str) -> Landscape:
    cfg = jackson(*overrides)
    return generate_landscape(cfg.landscape, cfg.fire, seed)


def test_seed_moves_the_homes_but_not_the_place() -> None:
    a, b, c = land(0), land(0), land(1)
    assert a.fingerprint() == b.fingerprint() != c.fingerprint()
    assert np.array_equal(a.elevation, c.elevation)
    assert np.array_equal(a.road, c.road)
    assert a.roads.exits == c.roads.exits
    assert not np.array_equal(a.struct_rc, c.struct_rc)


def test_map_gives_a_usable_town() -> None:
    cfg, x = jackson(), land()
    assert int((x.struct_kind == KIND_RESIDENCE).sum()) == cfg.landscape.n_residences
    assert x.n_structures == cfg.landscape.n_residences + cfg.landscape.n_lodging
    assert len({tuple(q) for q in x.struct_rc.tolist()}) == x.n_structures
    assert not x.road[x.struct_rc[:, 0], x.struct_rc[:, 1]].any()
    assert len(x.roads.exits) == 3
    for e in x.roads.exits:
        r, c = x.roads.rc(e)
        assert r in (0, 199) or c in (0, 199)
    for s in x.roads.nearest_node[x.struct_rc[:, 0] * 200 + x.struct_rc[:, 1]].tolist():
        assert np.isfinite(x.roads.path_length(s, x.roads.nearest_exit(s)))
    assert 1800 < x.elevation.min() < 1950 < 2500 < x.elevation.max()


def test_map_must_match_the_grid() -> None:
    with pytest.raises(ValueError, match="landscape asks for"):
        land(0, "landscape.rows=100")


def test_homes_start_with_the_surveyed_defensible_space() -> None:
    cfg = jackson("backend.name=rules")
    m = GYEModel(cfg)
    homes = m.struct_ds[m.land.struct_kind == KIND_RESIDENCE]
    share = np.bincount(homes, minlength=3) / len(homes)
    assert share == pytest.approx(cfg.pop_spec.initial_ds_p, abs=0.05)
    assert not GYEModel(load_config([TETON], ["backend.name=rules"])).struct_ds.any()


def test_starting_defensible_space_must_be_shares() -> None:
    with pytest.raises(ValidationError, match="initial_ds_p"):
        load_config(overrides=["population.valley_town.initial_ds_p=[0.5, 0.1, 0.1]"])


# ---- making the file


def test_projections_agree_with_known_points() -> None:
    # central meridian and equator are exact by definition
    x, y = utm12(np.array([-111.0]), np.array([0.0]))
    assert (x[0], y[0]) == pytest.approx((500_000.0, 0.0), abs=1e-6)
    x, y = albers(np.array([-96.0]), np.array([23.0]))
    assert (x[0], y[0]) == pytest.approx((0.0, 0.0), abs=1e-6)
    lon, lat = np.array([-110.85, -110.70]), np.array([43.42, 43.54])
    back = lonlat(*utm12(lon, lat))
    assert back[0] == pytest.approx(lon, abs=1e-7)
    assert back[1] == pytest.approx(lat, abs=1e-7)


def test_fuel_models_map_to_classes() -> None:
    got = fuel_class(np.array([91, 98, 102, 122, 162, 165, 183]))
    names = [FUEL_NAMES[i] for i in got]
    assert names == [
        "developed",
        "nonburnable",
        "grass",
        "sagebrush",
        "mixed_conifer",
        "lodgepole",
        "mixed_conifer",
    ]


def test_buildings_leave_the_road_and_none_are_lost() -> None:
    road = np.zeros((5, 5), np.int8)
    road[2] = 1
    count = np.zeros((5, 5), np.int16)
    count[2, 3], count[1, 3] = 4, 1
    out = off_road(count, road)
    assert out.sum() == 5
    assert not out[2].any()


def test_exits_run_from_the_centre_to_the_border() -> None:
    road = np.zeros((200, 200), np.int8)
    road[:, 50] = 1
    road[100, :] = 2
    paths = highway_exits(road)
    assert [p[-1] for p in paths] == [(100, 199), (100, 0)]
    for p in paths:
        assert p[0] == (100, 100)
        assert all(abs(a - c) + abs(b - d) == 1 for (a, b), (c, d) in pairwise(p))
