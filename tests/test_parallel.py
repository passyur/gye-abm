"""Every process pool must start its workers fresh (see gye_abm.parallel)."""

from __future__ import annotations

from pathlib import Path

from gye_abm.parallel import process_pool

ROOT = Path(__file__).resolve().parents[1]


def test_workers_are_spawned_not_forked() -> None:
    with process_pool(1) as ex:
        assert ex._mp_context.get_start_method() == "spawn"  # type: ignore[attr-defined]
        assert ex.submit(abs, -3).result(timeout=60) == 3


def test_no_pool_is_made_any_other_way() -> None:
    """Regression: forked workers hung CI on Linux for six hours a run."""
    bad = [
        str(f.relative_to(ROOT))
        for d in ("src", "analysis", "train", "fit")
        for f in (ROOT / d).rglob("*.py")
        if f.name != "parallel.py"
        and any(w in f.read_text() for w in ("ProcessPoolExecutor", "multiprocessing"))
    ]
    assert not bad, f"use gye_abm.parallel.process_pool in {bad}"
