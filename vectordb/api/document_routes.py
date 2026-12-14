"""Endpoints for documents and question answering (RAG)."""
from .context import ApiError, App, Request
from .params import to_int, to_text
from .. import rag

OLLAMA_HELP = ("Ollama unavailable. Install from https://ollama.com then run: "
               "ollama pull nomic-embed-text && ollama pull llama3.2")
PREVIEW_CHARS = 120


def insert(app: App, req: Request) -> dict:
    """POST /doc/insert  {"title": "...", "text": "..."}"""
    title = to_text(req.body.get("title"))
    text = to_text(req.body.get("text"))
    if not title or not text.strip():
        raise ApiError(400, "need title and text")

    ids = rag.add_document(title, text, app.documents, app.ollama)
    if ids is None:
        raise ApiError(503, OLLAMA_HELP)
    return {"ids": ids, "chunks": len(ids), "dims": app.documents.dims}


def delete(app: App, req: Request) -> dict:
    """DELETE /doc/delete/<id>"""
    return {"ok": app.documents.remove(int(req.path_args[0]))}


def list_documents(app: App, req: Request) -> list:
    """GET /doc/list"""
    result = []
    for doc in app.documents.all():
        preview = doc.text[:PREVIEW_CHARS]
        if len(doc.text) > PREVIEW_CHARS:
            preview += "…"
        result.append({"id": doc.id, "title": doc.title, "preview": preview,
                       "words": len(doc.text.split())})
    return result


def _retrieve(app: App, req: Request):
    """Shared by /doc/search and /doc/ask: returns (question, hits)."""
    question = to_text(req.body.get("question"))
    if not question:
        raise ApiError(400, "need question")
    k = max(1, to_int(req.body.get("k"), 3))
    hits = rag.retrieve(question, k, app.documents, app.ollama)
    if hits is None:
        raise ApiError(503, "Ollama unavailable")
    return question, hits


def _context(distance: float, doc) -> dict:
    return {"id": doc.id, "title": doc.title, "distance": round(distance, 4)}


def search(app: App, req: Request) -> dict:
    """POST /doc/search  {"question": "...", "k": 3}  (retrieval only)"""
    _, hits = _retrieve(app, req)
    return {"contexts": [_context(d, doc) for d, doc in hits]}


def ask(app: App, req: Request) -> dict:
    """POST /doc/ask  {"question": "...", "k": 3}  (retrieve, then generate)"""
    question, hits = _retrieve(app, req)
    answer = app.ollama.generate(rag.build_prompt(question, hits))
    return {"answer": answer,
            "model": app.ollama.gen_model,
            "contexts": [{**_context(d, doc), "text": doc.text} for d, doc in hits],
            "docCount": len(app.documents)}


ROUTES = [
    ("POST", r"/doc/insert", insert),
    ("DELETE", r"/doc/delete/(\d+)", delete),
    ("GET", r"/doc/list", list_documents),
    ("POST", r"/doc/search", search),
    ("POST", r"/doc/ask", ask),
]
