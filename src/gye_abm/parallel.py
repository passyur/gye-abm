"""Worker processes that start fresh, on every platform.

Python 3.12 *forks* workers on Linux by default. Polars already has threads running by
then, and a forked copy can wait forever on a lock one of them held: tests and cluster jobs
hang without an error. macOS starts workers fresh ("spawn"), so it never shows there.
"""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor


def process_pool(workers: int | None = None) -> ProcessPoolExecutor:
    """The only way this project makes a process pool (a test checks)."""
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
