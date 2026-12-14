"""Endpoints for the 16-D demo vectors."""
from .context import ApiError, App, Request
from .params import round_vector, to_int, to_text, to_vector
from .. import config


def _query_vector(app: App, req: Request) -> list:
    query = to_vector(req.query.get("v", ""))
    if len(query) != app.vectors.dims:
        raise ApiError(400, f"need {app.vectors.dims}D vector")
    return query


def search(app: App, req: Request) -> dict:
    """GET /search?v=...&k=5&metric=cosine&algo=hnsw&ef=50"""
    query = _query_vector(app, req)
    k = max(1, to_int(req.query.get("k"), 5))
    ef = max(k, to_int(req.query.get("ef"), config.HNSW_EF_SEARCH))
    metric = req.query.get("metric") or "cosine"
    algo = req.query.get("algo") or "hnsw"

    result = app.vectors.search(query, k, metric, algo, ef)
    hits = [{**hit, "distance": round(hit["distance"], 6),
             "embedding": round_vector(hit["embedding"])} for hit in result.hits]
    return {"results": hits, "latencyUs": result.latency_us,
            "algo": result.algo, "metric": result.metric, "ef": ef}


def insert(app: App, req: Request) -> dict:
    """POST /insert  {"metadata": "...", "category": "...", "embedding": [...]}"""
    metadata = to_text(req.body.get("metadata"))
    category = to_text(req.body.get("category"))
    embedding = to_vector(req.body.get("embedding"))
    if not metadata or len(embedding) != app.vectors.dims:
        raise ApiError(400, "invalid body")
    return {"id": app.vectors.insert(metadata, category, embedding)}


def delete(app: App, req: Request) -> dict:
    """DELETE /delete/<id>"""
    return {"ok": app.vectors.remove(int(req.path_args[0]))}


def items(app: App, req: Request) -> list:
    """GET /items"""
    return [{"id": v.id, "metadata": v.metadata, "category": v.category,
             "embedding": round_vector(v.emb)} for v in app.vectors.all()]


def benchmark(app: App, req: Request) -> dict:
    """GET /benchmark?v=...&k=5&metric=cosine"""
    query = _query_vector(app, req)
    k = max(1, to_int(req.query.get("k"), 5))
    return app.vectors.benchmark(query, k, req.query.get("metric") or "cosine")


def hnsw_info(app: App, req: Request) -> dict:
    """GET /hnsw-info"""
    return app.vectors.hnsw_info()


ROUTES = [
    ("GET", r"/search", search),
    ("POST", r"/insert", insert),
    ("DELETE", r"/delete/(\d+)", delete),
    ("GET", r"/items", items),
    ("GET", r"/benchmark", benchmark),
    ("GET", r"/hnsw-info", hnsw_info),
]
