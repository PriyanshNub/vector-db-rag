"""The two objects every route handler receives."""
from dataclasses import dataclass, field
from typing import Dict, Tuple

from ..document_store import DocumentStore
from ..ollama import OllamaClient
from ..vector_store import VectorStore


class ApiError(Exception):
    """Raise from a route to answer with an error status and message."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass
class App:
    """Long-lived state shared by all requests."""
    vectors: VectorStore
    documents: DocumentStore
    ollama: OllamaClient


@dataclass
class Request:
    """One parsed HTTP request."""
    query: Dict[str, str] = field(default_factory=dict)   # ?key=value
    body: dict = field(default_factory=dict)              # decoded JSON object
    path_args: Tuple[str, ...] = ()                       # regex groups from the URL
