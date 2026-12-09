from __future__ import annotations

import json

import numpy as np

from gye_abm.config import Config
from gye_abm.run import main
from gye_abm.seeding import Seeds, Stream


def test_streams_are_reproducible_and_independent() -> None:
    a, b = Seeds(7), Seeds(7)
    assert np.array_equal(a.rng(Stream.FIRE, 1, 2).random(5), b.rng(Stream.FIRE, 1, 2).random(5))
    assert not np.array_equal(
        a.rng(Stream.FIRE, 1, 2).random(5), a.rng(Stream.FIRE, 1, 3).random(5)
    )
    assert not np.array_equal(a.rng(Stream.FIRE).random(5), a.rng(Stream.BACKEND).random(5))
    assert not np.array_equal(a.rng(Stream.FIRE).random(5), Seeds(8).rng(Stream.FIRE).random(5))


def test_noop_run_writes_manifest(tmp_path) -> None:  # type: ignore[no-untyped-def]
    main(["--noop", "--out", str(tmp_path), "--run-id", "noop", "-o", "seed=3"])
    m = json.loads((tmp_path / "noop" / "manifest.json").read_text())
    for key in (
        "config",
        "git",
        "packages",
        "seeds",
        "hostname",
        "prompt_template_versions",
        "model_ids",
    ):
        assert key in m
    assert m["seeds"]["master"] == 3
    assert m["config"]["seed"] == 3
    assert m["noop"] is True
    assert Config.model_validate(m["config"]).seed == 3
