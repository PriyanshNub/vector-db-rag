"""HNSW — Hierarchical Navigable Small World graph (approximate search).

Nodes live on several layers. Upper layers are sparse "highways" used to get
close to the target quickly; layer 0 holds every node and is searched with a
beam of width ``ef``.

Each node links to a *diverse* set of neighbours, not just the closest ones (see
``_select_neighbours``). Without that, clustered data splits into islands that
search cannot cross.
"""
import heapq
import math
import random
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Tuple

from ..distance import DistFn, Vector
from ..models import VectorItem

Hit = Tuple[float, int]


@dataclass
class _Node:
    item: VectorItem
    max_layer: int
    nbrs: List[List[int]] = field(default_factory=list)   # nbrs[layer] -> ids


class HNSW:
    def __init__(self, m: int = 16, ef_build: int = 200, seed: int = 42) -> None:
        self.m = m
        self.m0 = 2 * m
        self.ef_build = ef_build
        self.level_mult = 1.0 / math.log(m)
        self.top_layer = -1
        self.entry_point = -1
        self.graph: Dict[int, _Node] = {}
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.graph)

    # ── helpers ──────────────────────────────────────────────────────
    def _random_level(self) -> int:
        return int(-math.log(1.0 - self._rng.random()) * self.level_mult)

    def _search_layer(self, q: Vector, entry: int, ef: int, layer: int,
                      dist: DistFn) -> List[Hit]:
        """Beam search on one layer; returns up to ``ef`` hits, nearest first."""
        g = self.graph
        d0 = dist(q, g[entry].item.emb)
        visited = {entry}
        candidates: List[Hit] = [(d0, entry)]    # min-heap: closest to expand
        found: List[Hit] = [(-d0, entry)]        # max-heap: best ef so far

        while candidates:
            cd, cid = heapq.heappop(candidates)
            if len(found) >= ef and cd > -found[0][0]:
                break
            node = g[cid]
            if layer >= len(node.nbrs):
                continue
            for nid in node.nbrs[layer]:
                if nid in visited or nid not in g:
                    continue
                visited.add(nid)
                nd = dist(q, g[nid].item.emb)
                if len(found) < ef or nd < -found[0][0]:
                    heapq.heappush(candidates, (nd, nid))
                    heapq.heappush(found, (-nd, nid))
                    if len(found) > ef:
                        heapq.heappop(found)

        return sorted((-nd, i) for nd, i in found)

    def _select_neighbours(self, scored: List[Hit], limit: int,
                           dist: DistFn) -> List[int]:
        """Pick up to ``limit`` links from ``scored`` (nearest first).

        The HNSW paper's heuristic (Algorithm 4): keep a candidate only if it is
        closer to the node than to every neighbour already kept. A candidate that
        fails is reachable through that neighbour, so the slot is better spent
        on a different direction. So a node may end up with fewer than ``limit``.
        """
        chosen: List[int] = []
        for distance, cid in scored:
            if len(chosen) == limit:
                break
            emb = self.graph[cid].item.emb
            if all(distance < dist(emb, self.graph[c].item.emb) for c in chosen):
                chosen.append(cid)
        return chosen

    def _descend(self, q: Vector, down_to: int, dist: DistFn) -> int:
        """Greedy walk from the top layer to ``down_to`` (exclusive)."""
        ep = self.entry_point
        for layer in range(self.top_layer, down_to, -1):
            if layer < len(self.graph[ep].nbrs):
                best = self._search_layer(q, ep, 1, layer, dist)
                if best:
                    ep = best[0][1]
        return ep

    # ── public API ───────────────────────────────────────────────────
    def insert(self, item: VectorItem, dist: DistFn) -> None:
        level = self._random_level()
        g = self.graph
        g[item.id] = _Node(item, level, [[] for _ in range(level + 1)])

        if self.entry_point == -1:
            self.entry_point, self.top_layer = item.id, level
            return

        ep = self._descend(item.emb, level, dist)
        for layer in range(min(self.top_layer, level), -1, -1):
            found = self._search_layer(item.emb, ep, self.ef_build, layer, dist)
            max_conn = self.m0 if layer == 0 else self.m
            chosen = self._select_neighbours(found, max_conn, dist)
            g[item.id].nbrs[layer] = chosen

            for nid in chosen:                      # connect back, then prune
                nbr = g.get(nid)
                if nbr is None:
                    continue
                while len(nbr.nbrs) <= layer:
                    nbr.nbrs.append([])
                conns = nbr.nbrs[layer]
                conns.append(item.id)
                if len(conns) > max_conn:
                    scored = sorted((dist(nbr.item.emb, g[c].item.emb), c)
                                    for c in conns if c in g)
                    nbr.nbrs[layer] = self._select_neighbours(scored, max_conn, dist)
            if found:
                ep = found[0][1]

        if level > self.top_layer:
            self.top_layer, self.entry_point = level, item.id

    def knn(self, q: Vector, k: int, ef: int, dist: DistFn) -> List[Hit]:
        if self.entry_point == -1:
            return []
        ep = self._descend(q, 0, dist)
        return self._search_layer(q, ep, max(ef, k), 0, dist)[:k]

    def remove(self, item_id: int) -> None:
        if item_id not in self.graph:
            return
        for node in self.graph.values():
            for layer in node.nbrs:
                if item_id in layer:
                    layer.remove(item_id)
        del self.graph[item_id]
        if self.entry_point == item_id:
            # Promote the node with the highest layer so the top layer stays valid.
            if self.graph:
                best = max(self.graph.values(), key=lambda n: n.max_layer)
                self.entry_point, self.top_layer = best.item.id, best.max_layer
            else:
                self.entry_point, self.top_layer = -1, -1

    def export(self) -> dict:
        """The graph links, for snapshots. Items are saved by the store."""
        return {"entry": self.entry_point, "top": self.top_layer,
                "nbrs": [[nid, node.nbrs] for nid, node in self.graph.items()]}

    def restore(self, items: Iterable[VectorItem], data: dict) -> None:
        """Reload a saved graph without recomputing any distances."""
        by_id = {item.id: item for item in items}
        self.graph = {nid: _Node(by_id[nid], len(nbrs) - 1, nbrs)
                      for nid, nbrs in data["nbrs"]}
        self.entry_point, self.top_layer = data["entry"], data["top"]

    def info(self) -> dict:
        """Graph structure for the UI visualiser."""
        n_layers = max(self.top_layer + 1, 1)
        nodes_per = [0] * n_layers
        edges_per = [0] * n_layers
        nodes, edges = [], []
        for nid, node in self.graph.items():
            nodes.append({"id": nid, "metadata": node.item.metadata,
                          "category": node.item.category, "maxLyr": node.max_layer})
            for layer in range(min(node.max_layer + 1, n_layers)):
                nodes_per[layer] += 1
                if layer < len(node.nbrs):
                    for other in node.nbrs[layer]:
                        if nid < other:              # count each edge once
                            edges_per[layer] += 1
                            edges.append({"src": nid, "dst": other, "lyr": layer})
        return {"topLayer": self.top_layer, "nodeCount": len(self.graph),
                "nodesPerLayer": nodes_per, "edgesPerLayer": edges_per,
                "nodes": nodes, "edges": edges}
