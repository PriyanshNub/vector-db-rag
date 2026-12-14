"""BM25 keyword search: ranks texts by the words they share with a query.

A word counts for more when it is rare across the collection, and for less each
extra time it repeats. Long texts are scaled down so length alone does not win.
"""
import math
import re
from collections import Counter
from typing import Dict, List, Tuple

K1 = 1.5    # how quickly repeated words stop adding score
B = 0.75    # how strongly long texts are penalised (0 = not at all)

# Words too common to say anything about what a text is about.
STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i in is it its of on or "
    "that the this to was what when where which who why will with you".split())


def tokenize(text: str) -> List[str]:
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]


class BM25:
    def __init__(self) -> None:
        self._docs: Dict[int, Counter] = {}   # id -> word counts

    def add(self, doc_id: int, text: str) -> None:
        self._docs[doc_id] = Counter(tokenize(text))

    def remove(self, doc_id: int) -> None:
        self._docs.pop(doc_id, None)

    def search(self, query: str, k: int) -> List[Tuple[float, int]]:
        """Up to ``k`` ``(score, id)`` pairs, best first. Higher is better.

        Texts sharing no word with the query are left out. This scans every
        text, which is fine at this scale; large systems use an inverted index.
        """
        if not self._docs:
            return []
        total = len(self._docs)
        average = sum(sum(c.values()) for c in self._docs.values()) / total
        scores: Dict[int, float] = {}
        for word in set(tokenize(query)):
            matches = [(i, c) for i, c in self._docs.items() if word in c]
            rarity = math.log(1 + (total - len(matches) + 0.5) / (len(matches) + 0.5))
            for doc_id, counts in matches:
                tf = counts[word]
                length = sum(counts.values())
                norm = K1 * (1 - B + B * length / average)
                scores[doc_id] = scores.get(doc_id, 0.0) + rarity * tf * (K1 + 1) / (tf + norm)
        return sorted(((s, i) for i, s in scores.items()),
                      key=lambda hit: (-hit[0], hit[1]))[:k]
