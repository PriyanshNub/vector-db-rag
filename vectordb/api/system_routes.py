"""Endpoints that describe the server itself."""
from .context import App, Request
from ..distance import METRICS


def status(app: App, req: Request) -> dict:
    """GET /status"""
    return {"ollamaAvailable": app.ollama.is_available(),
            "embedModel": app.ollama.embed_model,
            "genModel": app.ollama.gen_model,
            "docCount": len(app.documents),
            "docDims": app.documents.dims,
            "demoDims": app.vectors.dims,
            "demoCount": len(app.vectors)}


def stats(app: App, req: Request) -> dict:
    """GET /stats"""
    return {"count": len(app.vectors),
            "dims": app.vectors.dims,
            "algorithms": ["bruteforce", "kdtree", "hnsw"],
            "metrics": list(METRICS)}


ROUTES = [
    ("GET", r"/status", status),
    ("GET", r"/stats", stats),
]
