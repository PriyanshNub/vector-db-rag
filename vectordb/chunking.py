"""Split long text into overlapping word chunks for embedding."""
from typing import List

from . import config


def chunk_text(text: str, chunk_words: int = config.CHUNK_WORDS,
               overlap_words: int = config.CHUNK_OVERLAP) -> List[str]:
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_words:
        return [text]

    step = chunk_words - overlap_words
    chunks = []
    for start in range(0, len(words), step):
        end = min(start + chunk_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
    return chunks
