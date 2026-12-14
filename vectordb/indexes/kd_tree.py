"""KD-Tree: binary space partitioning, cycling through the axes.

Exact search that skips a whole subtree when the gap along one axis is already
larger than the worst match found so far. That rule holds for euclidean and
manhattan distance, but not for cosine, which compares directions.

For cosine we use this identity about unit-length vectors:

    cosine distance = euclidean distance² / 2

so a second tree holds every vector scaled to length 1, and cosine queries run
as euclidean searches on it.

Speed: works well in low dimensions and approaches brute force as dimensions
grow, because fewer subtrees can be skipped.
"""
import heapq
import math
from typing import Iterable, List, Optional, Tuple

from ..distance import DistFn, Vector, cosine, euclidean
from ..models import VectorItem

Hits = List[Tuple[float, int]]


def _unit(v: Vector) -> Optional[List[float]]:
    """``v`` scaled to length 1; ``None`` for a zero vector (it has no direction)."""
    length = math.sqrt(sum(x * x for x in v))
    return [x / length for x in v] if length > 1e-9 else None


class _Node:
    __slots__ = ("vector", "item_id", "left", "right")

    def __init__(self, vector: Vector, item_id: int) -> None:
        self.vector = vector
        self.item_id = item_id
        self.left: Optional["_Node"] = None
        self.right: Optional["_Node"] = None


class KDTree:
    def __init__(self, dims: int) -> None:
        self.dims = dims
        self.rebuild([])

    def insert(self, item: VectorItem) -> None:
        self.root = self._add(self.root, _Node(item.emb, item.id))
        unit = _unit(item.emb)
        if unit is None:
            self._zero_ids.append(item.id)
        else:
            self._unit_root = self._add(self._unit_root, _Node(unit, item.id))

    def rebuild(self, items: Iterable[VectorItem]) -> None:
        """Deleting from a KD-tree is awkward, so removal = rebuild."""
        self.root: Optional[_Node] = None           # original vectors
        self._unit_root: Optional[_Node] = None     # unit-length copies, for cosine
        self._zero_ids: List[int] = []
        for item in items:
            self.insert(item)

    def knn(self, q: Vector, k: int, dist: DistFn) -> Hits:
        unit_q = _unit(q) if dist is cosine else None
        if unit_q is None:
            return self._search(self.root, q, k, dist)

        hits = [(d * d / 2, i)
                for d, i in self._search(self._unit_root, unit_q, k, euclidean)]
        hits += [(1.0, i) for i in self._zero_ids]  # cosine() scores these 1.0
        return sorted(hits)[:k]

    def _add(self, root: Optional[_Node], node: _Node) -> _Node:
        """Hang ``node`` below ``root`` and return the (possibly new) root."""
        if root is None:
            return node
        cur, depth = root, 0
        while True:
            ax = depth % self.dims
            side = "left" if node.vector[ax] < cur.vector[ax] else "right"
            nxt = getattr(cur, side)
            if nxt is None:
                setattr(cur, side, node)
                return root
            cur, depth = nxt, depth + 1

    def _search(self, root: Optional[_Node], q: Vector, k: int, dist: DistFn) -> Hits:
        heap: Hits = []   # the best k so far, as a max-heap via negated distance

        # An explicit stack instead of recursion: inserting many similar vectors
        # makes a very deep tree, which would hit Python's recursion limit.
        # Each entry is (node, depth, closest distance anything in it could have).
        stack = [(root, 0, 0.0)]
        while stack:
            node, depth, bound = stack.pop()
            if node is None or (len(heap) >= k and bound >= -heap[0][0]):
                continue
            d = dist(q, node.vector)
            if len(heap) < k:
                heapq.heappush(heap, (-d, node.item_id))
            elif d < -heap[0][0]:
                heapq.heapreplace(heap, (-d, node.item_id))

            ax = depth % self.dims
            diff = q[ax] - node.vector[ax]
            closer, farther = (node.left, node.right) if diff < 0 else (node.right, node.left)
            stack.append((farther, depth + 1, abs(diff)))
            stack.append((closer, depth + 1, 0.0))     # popped first

        return sorted((-nd, i) for nd, i in heap)
