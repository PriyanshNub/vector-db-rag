"""Brute force: compare the query against every vector. Exact, O(N*d)."""
from typing import List, Tuple

from ..distance import DistFn, Vector
from ..models import VectorItem


class BruteForce:
    def __init__(self) -> None:
        self.items: List[VectorItem] = []

    def insert(self, item: VectorItem) -> None:
        self.items.append(item)

    def remove(self, item_id: int) -> None:
        self.items = [v for v in self.items if v.id != item_id]

    def knn(self, q: Vector, k: int, dist: DistFn) -> List[Tuple[float, int]]:
        scored = sorted((dist(q, v.emb), v.id) for v in self.items)
        return scored[:k]
