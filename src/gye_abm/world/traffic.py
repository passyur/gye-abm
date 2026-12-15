"""Mesoscopic evacuation traffic on the road graph.

Each tick a vehicle advances up to ``speed`` edges along its path. Each edge
lets at most ``capacity`` vehicles through per tick, so queues form at merges
and bottlenecks. A vehicle whose next node is burning re-routes around the fire
if it can; a vehicle on a burning node is entrapped (a harm proxy).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from gye_abm.world.roads import RoadNetwork


@dataclass
class Vehicle:
    agent_idx: int
    path: list[int]
    pos: int = 0
    entered_tick: int = 0
    exited_tick: int | None = None
    entrapped: bool = False

    @property
    def node(self) -> int:
        return self.path[self.pos]

    @property
    def done(self) -> bool:
        return self.exited_tick is not None or self.entrapped


@dataclass
class TrafficStats:
    moving: int = 0
    queued: int = 0
    exited: list[int] = field(default_factory=list)  # agent indices
    entrapped: list[int] = field(default_factory=list)


class Traffic:
    def __init__(self, roads: RoadNetwork, speed: int) -> None:
        self.roads = roads
        self.speed = speed
        self.cap: dict[tuple[int, int], int] = {}
        self._cap_int: dict[int, int] = {}
        for u, v, c in roads.graph.edges(data="capacity"):
            a, b = (u, v) if u < v else (v, u)
            cap = int(c)
            self.cap[(a, b)] = cap
            self._cap_int[(a << 32) | b] = cap
        self.vehicles: list[Vehicle] = []
        self._active: list[Vehicle] = []
        self._reroute_tick: int | None = None
        self._routes: dict[int, int] = {}
        self._routes_hot_bytes: bytes | None = None
        self.peak_queue = 0

    def clear_vehicles(self) -> None:
        """Take every vehicle off the road and forget the cached fire routes (capacities and
        ``peak_queue`` stay). Use this, not ``vehicles = []``: ``_active`` must stay in step."""
        self.vehicles = []
        self._active = []
        self._reroute_tick = None
        self._routes = {}
        self._routes_hot_bytes = None

    @property
    def active(self) -> list[Vehicle]:
        return list(self._active)

    @property
    def has_active(self) -> bool:
        return bool(self._active)

    def add(self, agent_idx: int, path: list[int], tick: int) -> Vehicle:
        v = Vehicle(agent_idx=agent_idx, path=path, entered_tick=tick)
        if len(path) <= 1:
            v.exited_tick = tick if path else None
            v.entrapped = not path
        self.vehicles.append(v)
        if not v.done:
            self._active.append(v)
        return v

    def _reroute(self, start: int, burning: np.ndarray, tick: int) -> list[int]:
        """Shortest path from ``start`` to an unburned exit around the fire ([] if none).
        Routes are worked out once per tick; set ``_reroute_tick = None`` to force it."""
        if self._reroute_tick != tick:
            roads = self.roads
            roads._ensure_adjacency()
            assert roads._nodes is not None
            hot_bytes = burning[roads._nodes].tobytes()
            if self._reroute_tick is None or hot_bytes != self._routes_hot_bytes:
                self._routes = roads.routes_to_exits(burning)
                self._routes_hot_bytes = hot_bytes
            self._reroute_tick = tick
        return self.roads.path_from(self._routes, start)

    def step(self, tick: int, burning_flat: np.ndarray) -> TrafficStats:
        """Advance all vehicles one tick. ``burning_flat`` is the flattened fire mask."""
        stats = TrafficStats()
        if not self._active:
            return stats
        b_bytes = burning_flat.astype(np.bool_, copy=False).tobytes()
        cap_int = self._cap_int
        speed = self.speed
        use: dict[int, int] = {}
        next_active: list[Vehicle] = []
        for v in self._active:
            if v.done:
                continue
            path = v.path
            pos = v.pos
            if b_bytes[path[pos]]:
                v.entrapped = True
                stats.entrapped.append(v.agent_idx)
                continue
            budget = speed
            queued = False
            last = len(path) - 1
            while budget > 0 and pos < last:
                a, b = path[pos], path[pos + 1]
                if b_bytes[b]:
                    new = self._reroute(a, burning_flat, tick)
                    if len(new) < 2:
                        queued = True  # stuck in front of the fire; may be caught next tick
                        break
                    v.path = path = new
                    pos = 0
                    last = len(path) - 1
                    continue
                key = (a << 32) | b if a < b else (b << 32) | a
                n = use.get(key, 0)
                if n >= cap_int[key]:
                    queued = True
                    break
                use[key] = n + 1
                pos += 1
                budget -= 1
            v.pos = pos
            if pos >= last:
                v.exited_tick = tick
                stats.exited.append(v.agent_idx)
            elif queued:
                stats.queued += 1
                next_active.append(v)
            else:
                stats.moving += 1
                next_active.append(v)
        self._active = next_active
        self.peak_queue = max(self.peak_queue, stats.queued)
        return stats


def choose_route(
    roads: RoadNetwork,
    traffic: Traffic,
    start: int,
    agent_type: str,
    official: bool,
    burning_flat: np.ndarray,
    dist: np.ndarray,
    tick: int,
) -> list[int]:
    """The path a household takes, given how it chose to leave (empty = cannot leave)."""
    if burning_flat[start]:
        return []
    if official:
        # official route: the exit whose path stays farthest from the fire
        dflat = dist.ravel()
        best: tuple[float, float, tuple[int, ...]] | None = None
        for ex in roads.exits:
            p_tup, p_arr = roads.path_to_cached(start, ex)
            if not p_tup:
                continue
            cand = (float(dflat[p_arr].min()), -len(p_tup), p_tup)
            if best is None or cand[:2] > best[:2]:
                best = cand
        return list(best[2]) if best else []
    if agent_type == "tourist":
        # visitors know the way they came in: the main highway
        return roads.path_to(start, roads.exits[0])
    # residents: shortest route that avoids fire they can see on the roads
    p = traffic._reroute(start, burning_flat, tick)
    return list(p) if p else roads.path_to(start, roads.nearest_exit(start))
