"""Worker processes that start fresh, on every platform, plus portable CPU/rank helpers.

Python 3.12 *forks* workers on Linux by default. Polars already has threads running by
then, and a forked copy can wait forever on a lock one of them held: tests and cluster jobs
hang without an error. Forking also breaks CUDA and CUDA-aware MPI/UCX contexts. macOS
starts workers fresh ("spawn"), so we enforce "spawn" everywhere and keep torch/mpi4py out
of this module so CPU workers never initialize GPU or MPI contexts.
"""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor

# Native BLAS/OpenMP/Polars thread controls across Apple Silicon (Accelerate/vecLib),
# Intel x86-64 (MKL/OpenMP), AMD x86-64 (AOCL/BLIS), OpenBLAS, NumExpr and Polars.
SINGLE_THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_MAX_THREADS",
    "POLARS_MAX_THREADS",
)

_RANK_PAIRS: tuple[tuple[str, str], ...] = (
    ("SLURM_ARRAY_TASK_ID", "SLURM_ARRAY_TASK_COUNT"),
    ("OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE"),
    ("PMI_RANK", "PMI_SIZE"),
    ("PMIX_RANK", "MPICH_WORLD_SIZE"),
    ("SLURM_PROCID", "SLURM_NTASKS"),
)

_LOCAL_RANK_VARS: tuple[str, ...] = (
    "LOCAL_RANK",
    "SLURM_LOCALID",
    "OMPI_COMM_WORLD_LOCAL_RANK",
    "MPI_LOCALRANKID",
    "PMI_LOCAL_RANK",
)


def configure_worker_threads() -> None:
    """Default native math and dataframe libraries to 1 thread so workers do not oversubscribe."""
    for var in SINGLE_THREAD_ENV_VARS:
        os.environ.setdefault(var, "1")


def available_cpus() -> int:
    """CPUs allocated to this process (respects Linux cgroups/Slurm/MPI affinity and macOS)."""
    if hasattr(os, "sched_getaffinity"):
        try:
            n = len(os.sched_getaffinity(0))
            if n > 0:
                return n
        except OSError:
            pass
    slurm = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm:
        try:
            n = int(slurm)
            if n > 0:
                return n
        except ValueError:
            pass
    return os.cpu_count() or 1


def detect_rank_shard(env: Mapping[str, str] | None = None) -> tuple[int, int]:
    """Return ``(rank, world_size)`` from Slurm or MPI env vars without importing mpi4py."""
    source = os.environ if env is None else env
    for rank_var, size_var in _RANK_PAIRS:
        raw_rank = source.get(rank_var)
        raw_size = source.get(size_var)
        if raw_rank is None or raw_size is None:
            continue
        try:
            rank, size = int(raw_rank), int(raw_size)
        except ValueError:
            continue
        if size >= 1 and 0 <= rank < size:
            return rank, size
    return 0, 1


def detect_local_rank(env: Mapping[str, str] | None = None) -> int | None:
    """Return the node-local rank (for multi-GPU binding) if launched under Slurm/MPI/torchrun."""
    source = os.environ if env is None else env
    for var in _LOCAL_RANK_VARS:
        raw = source.get(var)
        if raw is None:
            continue
        try:
            rank = int(raw)
        except ValueError:
            continue
        if rank >= 0:
            return rank
    return None


def process_pool(workers: int | None = None) -> ProcessPoolExecutor:
    """The only way this project makes a process pool (a test checks)."""
    configure_worker_threads()
    max_workers = available_cpus() if workers is None else workers
    return ProcessPoolExecutor(
        max_workers=max_workers, mp_context=multiprocessing.get_context("spawn")
    )
