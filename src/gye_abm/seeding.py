"""Seeding.

One master seed per run. Every random stream is derived from it with
``np.random.SeedSequence`` keyed by a fixed stream id plus an index path
(year, event, agent, ...). Because a stream is addressed by *what it is for*
rather than by draw order, swapping the decision backend (or a policy) cannot
shift the landscape, the population, the ignitions or the fire's random field.
This also gives common random numbers across policy and backend cells.
"""

from __future__ import annotations

from enum import IntEnum

import numpy as np


class Stream(IntEnum):
    LANDSCAPE = 1
    POPULATION = 2
    FIRE = 3
    BACKEND = 4
    WARNINGS = 5
    PRESENCE = 6
    LAND_MANAGER = 7
    POLICY = 8
    TOURISTS = 9
    TURNOVER = 10
    SOCIAL = 11
    LANDLORD = 12
    TRUTH_DESIGN = 13
    TRUTH_COEF = 14
    TRUTH_CHOICE = 15
    SURVEY_BACKEND = 16


class Seeds:
    """Factory for named, index-addressed child generators."""

    def __init__(self, master: int) -> None:
        if master < 0:
            raise ValueError("master seed must be non-negative")
        self.master = int(master)

    def seq(self, stream: Stream, *index: int) -> np.random.SeedSequence:
        return np.random.SeedSequence(
            entropy=self.master, spawn_key=(int(stream), *(int(i) for i in index))
        )

    def rng(self, stream: Stream, *index: int) -> np.random.Generator:
        return np.random.Generator(np.random.PCG64(self.seq(stream, *index)))

    def child_seeds(self) -> dict[str, int]:
        """A readable record of the top-level stream seeds, for the manifest."""
        return {s.name.lower(): int(self.seq(s).generate_state(1)[0]) for s in Stream}
