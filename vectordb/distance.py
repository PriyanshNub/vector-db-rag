"""Distance metrics. Smaller value = more similar for all of them."""
import math
from typing import Callable, Dict, Sequence

Vector = Sequence[float]
DistFn = Callable[[Vector, Vector], float]


def euclidean(a: Vector, b: Vector) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def cosine(a: Vector, b: Vector) -> float:
    """1 - cosine similarity (0 = same direction, 2 = opposite)."""
    dot = na = nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na < 1e-9 or nb < 1e-9:
        return 1.0
    return 1.0 - dot / (math.sqrt(na) * math.sqrt(nb))


def manhattan(a: Vector, b: Vector) -> float:
    return sum(abs(x - y) for x, y in zip(a, b))


METRICS: Dict[str, DistFn] = {
    "euclidean": euclidean,
    "cosine": cosine,
    "manhattan": manhattan,
}


def get_dist_fn(name: str) -> DistFn:
    """Look up a metric by name; unknown names fall back to euclidean."""
    return METRICS.get(name, euclidean)
