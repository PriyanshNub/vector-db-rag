"""Reciprocal rank fusion: merge several ranked lists into one.

Vector distances and BM25 scores are on unrelated scales, so only the
*positions* are used. An item gets 1 / (constant + rank) from every list it
appears in, so doing well in both lists beats topping just one.
"""
from typing import Dict, List, Sequence


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]],
                           constant: int = 60) -> List[int]:
    """``rankings`` are lists of ids, best first. Returns all ids, best first."""
    scores: Dict[int, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1 / (constant + rank)
    return sorted(scores, key=lambda item_id: (-scores[item_id], item_id))
