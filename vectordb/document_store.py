"""DocumentStore: document chunks, searchable by meaning and by keyword (for RAG)."""
import threading
from typing import Dict, List, Tuple

from . import config
from .bm25 import BM25
from .distance import Vector, cosine
from .fusion import reciprocal_rank_fusion
from .indexes import HNSW, BruteForce
from .models import DocItem, VectorItem
from .persistence import PersistentStore


def _as_vector(doc: DocItem) -> VectorItem:
    return VectorItem(doc.id, doc.title, "doc", doc.emb)


class DocumentStore(PersistentStore):
    def __init__(self) -> None:
        self._docs: Dict[int, DocItem] = {}
        self._hnsw = HNSW(config.HNSW_M, config.HNSW_EF_BUILD)
        self._bf = BruteForce()          # exact search for tiny collections
        self._bm25 = BM25()              # keyword index, rebuilt from the text
        self._lock = threading.Lock()
        self._next_id = 1
        self.dims = 0                    # learned from the first embedding

    def insert(self, title: str, text: str, emb: List[float]) -> int:
        with self._lock:
            doc_id = self._next_id
            self._commit({"op": "insert", "id": doc_id, "title": title,
                          "text": text, "emb": emb})
            return doc_id

    def remove(self, doc_id: int) -> bool:
        with self._lock:
            if doc_id not in self._docs:
                return False
            self._commit({"op": "delete", "id": doc_id})
            return True

    # ── applying and saving changes (see persistence.py) ─────────────
    def _apply(self, record: dict) -> None:
        doc_id = record["id"]
        if record["op"] == "insert" and doc_id not in self._docs:
            doc = DocItem(doc_id, record["title"], record["text"], record["emb"])
            self._add(doc)
            self._hnsw.insert(_as_vector(doc), cosine)
        elif record["op"] == "delete" and doc_id in self._docs:
            del self._docs[doc_id]
            self._hnsw.remove(doc_id)
            self._bf.remove(doc_id)
            self._bm25.remove(doc_id)
        self._next_id = max(self._next_id, doc_id + 1)

    def _add(self, doc: DocItem) -> None:
        """Everything except HNSW, which is either built or restored."""
        self.dims = self.dims or len(doc.emb)
        self._docs[doc.id] = doc
        self._bf.insert(_as_vector(doc))
        self._bm25.add(doc.id, f"{doc.title} {doc.text}")

    def _export(self) -> dict:
        return {"next_id": self._next_id, "dims": self.dims,
                "items": [vars(doc) for doc in self._docs.values()],
                "hnsw": self._hnsw.export()}

    def _restore(self, state: dict) -> None:
        for fields in state["items"]:
            self._add(DocItem(**fields))
        self._hnsw.restore(map(_as_vector, self._docs.values()), state["hnsw"])
        self._next_id = state["next_id"]
        self.dims = state["dims"]

    # ── queries ──────────────────────────────────────────────────────
    def search(self, q: Vector, k: int,
               max_dist: float = config.DOC_MAX_DISTANCE) -> List[Tuple[float, DocItem]]:
        """Vector search: ``(cosine distance, chunk)`` pairs, nearest first."""
        with self._lock:
            return [(d, self._docs[i]) for d, i in self._nearest(q, k, max_dist)]

    def hybrid_search(self, question: str, q: Vector, k: int,
                      max_dist: float = config.DOC_MAX_DISTANCE
                      ) -> List[Tuple[float, DocItem]]:
        """Vector and keyword search merged, best first.

        ``max_dist`` limits only the vector results: a chunk that contains the
        asked-for words is worth returning even if its embedding is far away.
        The distance returned is still the cosine distance, so the list is not
        necessarily sorted by it.
        """
        with self._lock:
            pool = max(k, config.HYBRID_CANDIDATES)
            by_meaning = [i for _, i in self._nearest(q, pool, max_dist)]
            by_keyword = [i for _, i in self._bm25.search(question, pool)]
            best = reciprocal_rank_fusion([by_meaning, by_keyword])[:k]
            return [(cosine(q, self._docs[i].emb), self._docs[i]) for i in best]

    def _nearest(self, q: Vector, k: int, max_dist: float) -> List[Tuple[float, int]]:
        if not self._docs:
            return []
        if len(self._docs) < config.DOC_BRUTE_FORCE_BELOW:
            raw = self._bf.knn(q, k, cosine)
        else:
            raw = self._hnsw.knn(q, k, config.HNSW_EF_SEARCH, cosine)
        return [(d, i) for d, i in raw if i in self._docs and d <= max_dist]

    def all(self) -> List[DocItem]:
        with self._lock:
            return list(self._docs.values())

    def __len__(self) -> int:
        with self._lock:
            return len(self._docs)
