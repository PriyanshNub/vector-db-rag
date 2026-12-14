"""VectorStore: the demo database. Keeps all three indexes in sync."""
import threading
import time
from dataclasses import dataclass
from typing import Dict, List

from . import config
from .distance import Vector, get_dist_fn
from .indexes import HNSW, BruteForce, KDTree
from .models import VectorItem
from .persistence import PersistentStore


@dataclass
class SearchResult:
    hits: List[dict]
    latency_us: int
    algo: str
    metric: str


class VectorStore(PersistentStore):
    def __init__(self, dims: int = config.DEMO_DIMS) -> None:
        self.dims = dims
        self._items: Dict[int, VectorItem] = {}
        self._bf = BruteForce()
        self._kd = KDTree(dims)
        self._hnsw = HNSW(config.HNSW_M, config.HNSW_EF_BUILD)
        self._lock = threading.Lock()
        self._next_id = 1

    def insert(self, metadata: str, category: str, emb: List[float]) -> int:
        with self._lock:
            item_id = self._next_id
            self._commit({"op": "insert", "id": item_id, "metadata": metadata,
                          "category": category, "emb": emb})
            return item_id

    def remove(self, item_id: int) -> bool:
        with self._lock:
            if item_id not in self._items:
                return False
            self._commit({"op": "delete", "id": item_id})
            return True

    # ── applying and saving changes (see persistence.py) ─────────────
    def _apply(self, record: dict) -> None:
        item_id = record["id"]
        if record["op"] == "insert" and item_id not in self._items:
            item = VectorItem(item_id, record["metadata"], record["category"],
                              record["emb"])
            self._add(item)
            self._hnsw.insert(item, get_dist_fn("cosine"))
        elif record["op"] == "delete" and item_id in self._items:
            del self._items[item_id]
            self._bf.remove(item_id)
            self._hnsw.remove(item_id)
            self._kd.rebuild(self._items.values())
        self._next_id = max(self._next_id, item_id + 1)   # ids are never reused

    def _add(self, item: VectorItem) -> None:
        """Everything except HNSW, which is either built or restored."""
        self._items[item.id] = item
        self._bf.insert(item)
        self._kd.insert(item)

    def _export(self) -> dict:
        return {"next_id": self._next_id,
                "items": [vars(item) for item in self._items.values()],
                "hnsw": self._hnsw.export()}

    def _restore(self, state: dict) -> None:
        for fields in state["items"]:
            self._add(VectorItem(**fields))
        self._hnsw.restore(self._items.values(), state["hnsw"])
        self._next_id = state["next_id"]

    # ── queries ──────────────────────────────────────────────────────
    def _run(self, algo: str, q: Vector, k: int, metric: str, ef: int):
        dist = get_dist_fn(metric)
        if algo == "bruteforce":
            return self._bf.knn(q, k, dist)
        if algo == "kdtree":
            return self._kd.knn(q, k, dist)
        return self._hnsw.knn(q, k, ef, dist)

    def search(self, q: Vector, k: int, metric: str, algo: str,
               ef: int = config.HNSW_EF_SEARCH) -> SearchResult:
        with self._lock:
            t0 = time.perf_counter()
            raw = self._run(algo, q, k, metric, ef)
            us = int((time.perf_counter() - t0) * 1e6)
            hits = [{"id": i, "metadata": self._items[i].metadata,
                     "category": self._items[i].category,
                     "distance": d, "embedding": self._items[i].emb}
                    for d, i in raw if i in self._items]
        return SearchResult(hits, us, algo, metric)

    def benchmark(self, q: Vector, k: int, metric: str) -> dict:
        with self._lock:
            def timed(algo: str) -> int:
                t0 = time.perf_counter()
                self._run(algo, q, k, metric, config.HNSW_EF_SEARCH)
                return int((time.perf_counter() - t0) * 1e6)
            return {"bruteforceUs": timed("bruteforce"), "kdtreeUs": timed("kdtree"),
                    "hnswUs": timed("hnsw"), "itemCount": len(self._items)}

    def all(self) -> List[VectorItem]:
        with self._lock:
            return list(self._items.values())

    def hnsw_info(self) -> dict:
        with self._lock:
            return self._hnsw.info()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)
