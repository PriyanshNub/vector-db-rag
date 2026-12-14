"""Measure how accurate and how fast the indexes are.

Ground truth comes from brute force, which is exact. An index is then scored by
recall@k (the share of the true k nearest neighbours it returns) and by its
per-query latency. ``benchmark.py`` is the command-line front end.
"""
import math
import random
import time
from typing import Callable, List, Sequence, Tuple

from .distance import DistFn, Vector
from .indexes import HNSW, BruteForce, KDTree
from .models import VectorItem

Hits = List[Tuple[float, int]]
SearchFn = Callable[[Vector], Hits]


# ── test data ────────────────────────────────────────────────────────
def make_vectors(count: int, dims: int, clusters: int, seed: int,
                 spread: float = 0.15) -> Tuple[Callable[[int], List[List[float]]], List[List[float]]]:
    """Random vectors, plus a sampler for queries from the same distribution.

    ``clusters=0`` gives uniform noise. Otherwise points are Gaussian blobs,
    which is closer to how real embeddings bunch up by topic.
    """
    rng = random.Random(seed)
    centers = [[rng.random() for _ in range(dims)] for _ in range(clusters)]

    def sample(n: int) -> List[List[float]]:
        if not centers:
            return [[rng.random() for _ in range(dims)] for _ in range(n)]
        return [[c + rng.gauss(0, spread) for c in rng.choice(centers)] for _ in range(n)]

    return sample, sample(count)


# ── scoring ──────────────────────────────────────────────────────────
def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(pct / 100 * len(ordered)) - 1)]


def recall(found: Hits, truth: Hits) -> float:
    """Share of the true neighbours that were found.

    Scored by distance rather than id, so an equally close item counts.
    """
    if not truth:
        return 1.0
    cutoff = truth[-1][0] + 1e-12
    return min(sum(d <= cutoff for d, _ in found), len(truth)) / len(truth)


def measure(search: SearchFn, queries: Sequence[Vector], truths: Sequence[Hits]) -> dict:
    """Run every query once; return mean recall and latency in milliseconds."""
    latencies, recalls = [], []
    for query, truth in zip(queries, truths):
        start = time.perf_counter()
        found = search(query)
        latencies.append((time.perf_counter() - start) * 1000)
        recalls.append(recall(found, truth))
    return {"recall": sum(recalls) / len(recalls),
            "p50_ms": percentile(latencies, 50),
            "p95_ms": percentile(latencies, 95)}


# ── the sweep ────────────────────────────────────────────────────────
def run_sweep(vectors: Sequence[Vector], queries: Sequence[Vector], k: int,
              dist: DistFn, m_values: Sequence[int], ef_values: Sequence[int],
              ef_build: int, report: Callable[[dict], None]) -> None:
    """Benchmark brute force, KD-tree, then HNSW for every (M, ef) pair.

    ``report`` is called with each result row as soon as it is ready.
    """
    items = [VectorItem(i, "", "", list(v)) for i, v in enumerate(vectors)]

    brute = BruteForce()
    for item in items:
        brute.insert(item)
    truths = [brute.knn(q, k, dist) for q in queries]

    def row(index: str, search: SearchFn, m=None, ef=None, build_s=0.0) -> None:
        report({"index": index, "M": m, "ef": ef, "build_s": build_s,
                **measure(search, queries, truths)})

    row("bruteforce", lambda q: brute.knn(q, k, dist))

    start = time.perf_counter()
    tree = KDTree(len(items[0].emb))
    tree.rebuild(items)
    row("kdtree", lambda q: tree.knn(q, k, dist), build_s=time.perf_counter() - start)

    for m in m_values:
        start = time.perf_counter()
        graph = HNSW(m, ef_build)
        for item in items:
            graph.insert(item, dist)
        build_s = time.perf_counter() - start
        for ef in ef_values:
            row("hnsw", lambda q: graph.knn(q, k, ef, dist), m, ef, build_s)
