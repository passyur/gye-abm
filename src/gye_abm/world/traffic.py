"""Mesoscopic evacuation traffic on the road graph.

Each tick a vehicle advances up to ``speed`` edges along its path. Each edge
lets at most ``capacity`` vehicles through per tick, so queues form at merges
and bottlenecks. A vehicle whose next node is burning re-routes around the fire
if it can; a vehicle on a burning node is entrapped (a harm proxy).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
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
        for u, v, c in roads.graph.edges(data="capacity"):
            self.cap[(u, v) if u < v else (v, u)] = int(c)
        self.vehicles: list[Vehicle] = []
        self._reroute_tick: int | None = None
        self._reroute_paths: dict[int, list[int]] = {}
        self.peak_queue = 0

    @property
    def active(self) -> list[Vehicle]:
        return [v for v in self.vehicles if not v.done]

    def add(self, agent_idx: int, path: list[int], tick: int) -> Vehicle:
        v = Vehicle(agent_idx=agent_idx, path=path, entered_tick=tick)
        if len(path) <= 1:
            v.exited_tick = tick if path else None
            v.entrapped = not path
        self.vehicles.append(v)
        return v

    def _reroute(self, start: int, burning: np.ndarray, tick: int) -> list[int]:
        if self._reroute_tick != tick:
            blocked = [n for n in self.roads.graph.nodes if burning[n]]
            view = nx.restricted_view(self.roads.graph, blocked, [])
            exits = [e for e in self.roads.exits if not burning[e]]
            self._reroute_paths = {}
            if exits:
                _, paths = nx.multi_source_dijkstra(view, exits)
                self._reroute_paths = {n: p[::-1] for n, p in paths.items()}
            self._reroute_tick = tick
        return self._reroute_paths.get(start, [])

    def step(self, tick: int, burning_flat: np.ndarray) -> TrafficStats:
        """Advance all vehicles one tick. ``burning_flat`` is the flattened fire mask."""
        stats = TrafficStats()
        use: dict[tuple[int, int], int] = {}
        for v in self.vehicles:
            if v.done:
                continue
            if burning_flat[v.node]:
                v.entrapped = True
                stats.entrapped.append(v.agent_idx)
                continue
            budget = self.speed
            queued = False
            while budget > 0 and v.pos < len(v.path) - 1:
                a, b = v.path[v.pos], v.path[v.pos + 1]
                if burning_flat[b]:
                    new = self._reroute(a, burning_flat, tick)
                    if len(new) < 2:
                        queued = True  # stuck in front of the fire; may be caught next tick
                        break
                    v.path, v.pos = new, 0
                    continue
                key = (a, b) if a < b else (b, a)
                n = use.get(key, 0)
                if n >= self.cap[key]:
                    queued = True
                    break
                use[key] = n + 1
                v.pos += 1
                budget -= 1
            if v.pos >= len(v.path) - 1:
                v.exited_tick = tick
                stats.exited.append(v.agent_idx)
            elif queued:
                stats.queued += 1
            else:
                stats.moving += 1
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
        best: tuple[float, float, list[int]] | None = None
        for ex in roads.exits:
            p = roads.path_to(start, ex)
            if not p:
                continue
            cand = (float(dflat[p].min()), -len(p), p)
            if best is None or cand[:2] > best[:2]:
                best = cand
        return best[2] if best else []
    if agent_type == "tourist":
        # visitors know the way they came in: the main highway
        return roads.path_to(start, roads.exits[0])
    # residents: shortest route that avoids fire they can see on the roads
    p = traffic._reroute(start, burning_flat, tick)
    return list(p) if p else roads.path_to(start, roads.nearest_exit(start))
