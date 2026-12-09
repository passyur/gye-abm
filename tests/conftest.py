from __future__ import annotations

from pathlib import Path

import pytest

from gye_abm.config import Config, load_config

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"

# A small, fast world for unit tests. Same structure as the default, fewer cells.
SMALL = [
    "landscape.rows=80",
    "landscape.cols=80",
    "landscape.n_residences=120",
    "landscape.n_lodging=6",
    "landscape.n_campsites=12",
    "event.ignition_min_dist_cells=8",
    "event.ignition_max_dist_cells=20",
    "event.smoke_radius=25",
    "warnings.ready_dist=30",
    "warnings.set_dist=18",
    "warnings.go_dist=10",
    "land_manager.cells_per_year=60",
]


def small_config(*overrides: str) -> Config:
    return load_config(overrides=[*SMALL, *overrides])


@pytest.fixture
def small_cfg() -> Config:
    return small_config()


@pytest.fixture(scope="session")
def behavioral_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small behavioral model (MNL + GBT) fit once per test session."""
    from gye_abm.backends.fit_truth import fit_on_truth

    out = tmp_path_factory.mktemp("models") / "truth_small"
    cfg = load_config(overrides=["truth.n_respondents=1200"])
    fit_on_truth(cfg, gbt=True, out=out)
    return out
