"""RAG pipeline: text -> chunks -> embeddings -> retrieval -> LLM answer.

The HTTP routes call these functions; nothing here knows about HTTP.
"""
from typing import List, Optional, Tuple

from . import config
from .chunking import chunk_text
from .document_store import DocumentStore
from .models import DocItem
from .ollama import OllamaClient

Hits = List[Tuple[float, DocItem]]

PROMPT_INSTRUCTIONS = (
    "You are a helpful assistant. Answer the user's question directly. "
    "Use the provided context if it contains relevant information. "
    "If it doesn't, just use your own general knowledge. "
    "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like "
    "'the context doesn't mention'. Just answer the question naturally.\n\n"
)


def add_document(title: str, text: str, store: DocumentStore,
                 ollama: OllamaClient) -> Optional[List[int]]:
    """Chunk, embed and store a document.

    Returns the new chunk ids, or ``None`` if embedding failed. Every chunk is
    embedded before any is stored, so a failure never leaves half a document.
    """
    chunks = chunk_text(text)
    embeddings = []
    for chunk in chunks:
        emb = ollama.embed(chunk)
        if not emb:
            return None
        embeddings.append(emb)

    ids = []
    for number, (chunk, emb) in enumerate(zip(chunks, embeddings), start=1):
        chunk_title = f"{title} [{number}/{len(chunks)}]" if len(chunks) > 1 else title
        ids.append(store.insert(chunk_title, chunk, emb))
    return ids


def retrieve(question: str, k: int, store: DocumentStore,
             ollama: OllamaClient) -> Optional[Hits]:
    """The ``k`` best chunks for ``question``; ``None`` if embedding failed."""
    emb = ollama.embed(question)
    if not emb:
        return None
    if config.HYBRID_SEARCH:
        return store.hybrid_search(question, emb, k)
    return store.search(emb, k)


def build_prompt(question: str, hits: Hits) -> str:
    context = "".join(f"[{n}] {doc.title}:\n{doc.text}\n\n"
                      for n, (_, doc) in enumerate(hits, start=1))
    return f"{PROMPT_INSTRUCTIONS}Context:\n{context}Question: {question}\n\nAnswer:"
