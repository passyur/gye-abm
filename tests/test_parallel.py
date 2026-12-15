"""Every process pool must start its workers fresh (see gye_abm.parallel)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from gye_abm.parallel import (
    SINGLE_THREAD_ENV_VARS,
    available_cpus,
    configure_worker_threads,
    detect_local_rank,
    detect_rank_shard,
    process_pool,
)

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


def test_configure_worker_threads_sets_all_single_thread_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in SINGLE_THREAD_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    configure_worker_threads()
    for var in SINGLE_THREAD_ENV_VARS:
        assert os.environ[var] == "1"
    # Existing user override is preserved
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    configure_worker_threads()
    assert os.environ["OMP_NUM_THREADS"] == "4"


def test_available_cpus_respects_slurm_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    assert available_cpus() >= 1
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2})
        assert available_cpus() == 3
    else:
        monkeypatch.setenv("SLURM_CPUS_PER_TASK", "6")
        assert available_cpus() == 6


def test_detect_rank_shard_handles_slurm_mpi_and_default() -> None:
    assert detect_rank_shard({}) == (0, 1)
    assert detect_rank_shard({"SLURM_ARRAY_TASK_ID": "2", "SLURM_ARRAY_TASK_COUNT": "8"}) == (2, 8)
    assert detect_rank_shard({"OMPI_COMM_WORLD_RANK": "3", "OMPI_COMM_WORLD_SIZE": "4"}) == (3, 4)
    assert detect_rank_shard({"PMI_RANK": "1", "PMI_SIZE": "6"}) == (1, 6)
    assert detect_rank_shard({"SLURM_PROCID": "0", "SLURM_NTASKS": "2"}) == (0, 2)
    # Invalid / out-of-range falls back safely
    assert detect_rank_shard({"OMPI_COMM_WORLD_RANK": "5", "OMPI_COMM_WORLD_SIZE": "4"}) == (0, 1)


def test_detect_local_rank_reads_mpi_and_slurm() -> None:
    assert detect_local_rank({}) is None
    assert detect_local_rank({"LOCAL_RANK": "2"}) == 2
    assert detect_local_rank({"SLURM_LOCALID": "1"}) == 1
    assert detect_local_rank({"OMPI_COMM_WORLD_LOCAL_RANK": "3"}) == 3
    assert detect_local_rank({"LOCAL_RANK": "bad"}) is None
