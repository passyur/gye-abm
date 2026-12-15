"""Road network: a networkx graph over road cells with per-edge capacity."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from scipy import ndimage

from gye_abm.config import LandscapeConfig

Cell = tuple[int, int]


@dataclass
class RoadNetwork:
    graph: nx.Graph  # nodes are flat cell ids r * cols + c
    cols: int
    exits: list[int]  # exits[0] is the primary exit (main highway)
    nearest_node: np.ndarray = field(repr=False)  # flat cell id -> nearest connected road node
    _next_hop: dict[int, dict[int, int]] = field(default_factory=dict, repr=False)
    _dist: dict[int, dict[int, float]] = field(default_factory=dict, repr=False)
    _adj: dict[int, tuple[int, ...]] | None = field(default=None, repr=False)
    _nodes: np.ndarray | None = field(default=None, repr=False)
    _unit: bool = field(default=False, repr=False)
    _static_paths: dict[tuple[int, int], tuple[tuple[int, ...], np.ndarray]] = field(
        default_factory=dict, repr=False
    )

    def rc(self, node: int) -> Cell:
        return divmod(node, self.cols)

    def node(self, r: int, c: int) -> int:
        return r * self.cols + c

    def capacity(self, u: int, v: int) -> int:
        return int(self.graph.edges[u, v]["capacity"])

    def _ensure(self, exit_node: int) -> None:
        if exit_node not in self._next_hop:
            adj = self._ensure_adjacency()
            if self._unit:
                hop: dict[int, int] = {}
                dist: dict[int, float] = {exit_node: 0.0}
                queue = [exit_node]
                for v in queue:
                    dv = dist[v] + 1.0
                    for u in adj[v]:
                        if u not in dist:
                            dist[u] = dv
                            hop[u] = v
                            queue.append(u)
                self._next_hop[exit_node] = hop
                self._dist[exit_node] = dist
            else:
                pred, dist = nx.dijkstra_predecessor_and_distance(self.graph, exit_node)
                self._next_hop[exit_node] = {n: p[0] for n, p in pred.items() if p}
                self._dist[exit_node] = dist

    def path_length(self, start: int, exit_node: int) -> float:
        self._ensure(exit_node)
        return self._dist[exit_node].get(start, float("inf"))

    def path_to_cached(self, start: int, exit_node: int) -> tuple[tuple[int, ...], np.ndarray]:
        """Cached static shortest path as (tuple of nodes, read-only int64 ndarray)."""
        key = (start, exit_node)
        cached = self._static_paths.get(key)
        if cached is not None:
            return cached
        self._ensure(exit_node)
        path: tuple[int, ...]
        if start == exit_node:
            path = (start,)
        else:
            hops = self._next_hop[exit_node]
            if start not in hops:
                path = ()
            else:
                nodes = [start]
                n = start
                while n != exit_node:
                    n = hops[n]
                    nodes.append(n)
                path = tuple(nodes)
        arr = np.asarray(path, dtype=np.int64)
        arr.flags.writeable = False
        cached = (path, arr)
        self._static_paths[key] = cached
        return cached

    def path_to(self, start: int, exit_node: int) -> list[int]:
        """Shortest path from start to exit on the static network."""
        return list(self.path_to_cached(start, exit_node)[0])

    def _ensure_adjacency(self) -> dict[int, tuple[int, ...]]:
        """Neighbors in the graph's own order. Built once; the graph is not changed after."""
        if self._adj is None:
            g = self.graph
            self._adj = {n: tuple(g.adj[n]) for n in g.nodes}
            self._nodes = np.fromiter(g.nodes, dtype=np.int64, count=g.number_of_nodes())
            self._unit = all(w == 1.0 for *_, w in g.edges(data="weight", default=1.0))
        return self._adj

    def routes_to_exits(self, burning: np.ndarray) -> dict[int, int]:
        """Shortest routes from every reachable road node to the nearest unburned exit, avoiding
        burning nodes, as a map node -> next node toward the exit (-1 at an exit).

        Every road has unit weight, so this is a breadth-first search from the exits in
        ``exits`` order, visiting neighbors in the graph's order. That is the order networkx's
        ``multi_source_dijkstra`` settles ties in with unit weights, so the routes are the same
        ones it gives, about 15 times faster (``tests/test_world.py`` checks they match).
        Networks with other weights fall back to networkx.
        """
        adj = self._ensure_adjacency()
        assert self._nodes is not None
        parent: dict[int, int] = {}
        if not self._unit:
            hot = set(self._nodes[burning[self._nodes]].tolist())
            view = nx.restricted_view(self.graph, list(hot), [])
            exits = [e for e in self.exits if e not in hot]
            if exits:
                _, paths = nx.multi_source_dijkstra(view, exits)
                parent = {n: (p[-2] if len(p) > 1 else -1) for n, p in paths.items()}
            return parent
        seen = bytearray(burning.astype(np.bool_, copy=False).tobytes())
        queue: list[int] = []
        for e in self.exits:
            if not seen[e]:
                seen[e] = 1
                parent[e] = -1
                queue.append(e)
        for v in queue:  # grows while iterated: first in, first out
            for u in adj[v]:
                if not seen[u]:
                    seen[u] = 1
                    parent[u] = v
                    queue.append(u)
        return parent

    @staticmethod
    def path_from(parent: dict[int, int], start: int) -> list[int]:
        """The route from ``start`` to its exit in a :meth:`routes_to_exits` map ([] if none)."""
        if start not in parent:
            return []
        path = [start]
        n = parent[start]
        while n != -1:
            path.append(n)
            n = parent[n]
        return path

    def nearest_exit(self, start: int) -> int:
        return min(self.exits, key=lambda e: self.path_length(start, e))

    def path_avoiding(
        self, start: int, blocked: Iterable[int], exits: Iterable[int] | None = None
    ) -> list[int]:
        """Shortest path from start to any of ``exits`` that avoids ``blocked`` nodes."""
        blocked_set = set(blocked)
        blocked_set.discard(start)
        targets = [e for e in (exits or self.exits) if e not in blocked_set]
        if not targets:
            return []
        view = nx.restricted_view(self.graph, list(blocked_set), [])
        best: list[int] = []
        try:
            lengths, paths = nx.single_source_dijkstra(view, start)
        except nx.NodeNotFound:
            return []
        best_len = float("inf")
        for t in targets:
            if t in lengths and lengths[t] < best_len:
                best_len, best = lengths[t], paths[t]
        return list(best)


def build_road_network(
    road: np.ndarray,
    *,
    exit_paths: list[list[Cell]],
    highway_cells: set[Cell],
    town: np.ndarray,
    cfg: LandscapeConfig,
    rng: np.random.Generator,
) -> RoadNetwork:
    R, C = road.shape
    G = nx.Graph()
    rr, cc = np.nonzero(road)
    for r, c in zip(rr.tolist(), cc.tolist(), strict=True):
        G.add_node(r * C + c)
    for r, c in zip(rr.tolist(), cc.tolist(), strict=True):
        for dr, dc in ((0, 1), (1, 0)):
            r2, c2 = r + dr, c + dc
            if r2 < R and c2 < C and road[r2, c2]:
                hw = (r, c) in highway_cells and (r2, c2) in highway_cells
                G.add_edge(
                    r * C + c,
                    r2 * C + c2,
                    weight=1.0,
                    capacity=cfg.road_capacity_highway if hw else cfg.road_capacity_local,
                    kind="highway" if hw else "local",
                )

    exits: list[int] = []
    for path in exit_paths:
        end = path[-1]
        exits.append(end[0] * C + end[1])
        # bottlenecks: bridges / canyons on the stretch between town and the edge
        rural = [i for i, rc in enumerate(path[:-1]) if not town[rc]]
        if cfg.n_bottlenecks and len(rural) > 4:
            lo, hi = int(len(rural) * 0.3), max(int(len(rural) * 0.7), int(len(rural) * 0.3) + 1)
            k = min(cfg.n_bottlenecks, hi - lo)
            for i in rng.choice(np.arange(lo, hi), size=k, replace=False):
                a, b = path[rural[int(i)]], path[rural[int(i)] + 1]
                u, v = a[0] * C + a[1], b[0] * C + b[1]
                if G.has_edge(u, v):
                    G.edges[u, v]["capacity"] = cfg.road_capacity_bottleneck
                    G.edges[u, v]["kind"] = "bottleneck"

    # keep only road cells connected to an exit
    keep: set[int] = set()
    for comp in nx.connected_components(G):
        if any(e in comp for e in exits):
            keep |= comp
    G.remove_nodes_from([n for n in list(G.nodes) if n not in keep])

    connected = np.zeros((R, C), bool)
    for n in G.nodes:
        connected[divmod(n, C)] = True
    _, (ir, ic) = ndimage.distance_transform_edt(~connected, return_indices=True)
    nearest = (ir * C + ic).astype(np.int64).ravel()
    return RoadNetwork(graph=G, cols=C, exits=exits, nearest_node=nearest)
