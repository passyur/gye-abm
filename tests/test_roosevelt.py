"""The Roosevelt Fire check: its map and the helpers that score a run."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.roosevelt import MAP, buffer_baseline, edge, load, run, sorensen  # noqa: E402

pytestmark = pytest.mark.skipif(not (ROOT / MAP).exists(), reason="no Roosevelt map")


@pytest.fixture(scope="module")
def m() -> dict[str, np.ndarray]:
    return load(ROOT / MAP)


def test_map_is_whole(m: dict[str, np.ndarray]) -> None:
    shape = m["fuel"].shape
    assert shape == (310, 450)
    assert all(m[k].shape == shape for k in ("elevation", "road", "homes", "start", "end"))
    assert 1900 < m["elevation"].min() < m["elevation"].max() < 3200
    # the day's growth: about 3,200 ha in the window, and the start lies inside the end
    grew = (m["end"] & ~m["start"]).sum() * 0.25
    assert 3000 < grew < 3400
    assert (m["start"] & ~m["end"]).sum() < 10
    assert m["homes"][m["end"] & ~m["start"]].sum() > 50


def test_sorensen() -> None:
    a = np.zeros((4, 4), bool)
    a[:2] = True
    assert sorensen(a, a) == 1.0
    assert sorensen(a, ~a) == 0.0
    b = a.copy()
    b[0] = False
    assert sorensen(a, b) == pytest.approx(2 * 4 / (8 + 4))


def test_edge_is_the_rim_inside_the_map() -> None:
    s = np.zeros((9, 9), bool)
    s[2:7, 2:7] = True
    e = edge(s)
    assert e.sum() == 16 and not e[3:6, 3:6].any()
    s[:, :3] = True  # touching the map's border: border cells never light
    assert not edge(s)[:, 0].any()


def test_baseline_matches_the_observed_area(m: dict[str, np.ndarray]) -> None:
    base = buffer_baseline(m)
    assert base.sum() == (m["end"] & ~m["start"]).sum()
    assert not (base & m["start"]).any()


def test_run_is_reproducible() -> None:
    a, b = run(("normal", 3)), run(("normal", 3))
    assert a["grown"] == b["grown"]
    assert a["grown"][0] <= a["grown"][-1]  # type: ignore[index]
