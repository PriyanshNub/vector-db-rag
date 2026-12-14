"""HTTP plumbing on the standard library: routing, JSON, CORS, static files.

To add an endpoint, write a handler ``fn(app, request)`` that returns something
JSON-serialisable and add it to the ``ROUTES`` list of a ``*_routes.py`` module.
For a failed request, raise ``ApiError(status, message)``.
"""
import json
import mimetypes
import re
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, unquote, urlsplit

from . import document_routes, system_routes, vector_routes
from .context import ApiError, App, Request
from .. import config

ROUTES = [(method, re.compile(pattern), handler)
          for module in (vector_routes, document_routes, system_routes)
          for method, pattern, handler in module.ROUTES]


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"      # keep-alive, used by the bulk loader
    disable_nagle_algorithm = True     # otherwise keep-alive requests stall ~40 ms
    app: App                           # set by create_server()

    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def do_DELETE(self):
        self._dispatch("DELETE")

    def do_OPTIONS(self):              # CORS preflight
        self._send(204, b"", "text/plain")

    def log_message(self, *args):      # stay quiet during bulk loads
        pass

    def _dispatch(self, method: str) -> None:
        url = urlsplit(self.path)
        body = self._read_body()       # always consume it, even for a 404
        for route_method, pattern, handler in ROUTES:
            match = pattern.fullmatch(url.path)
            if route_method == method and match:
                request = Request(dict(parse_qsl(url.query)), body, match.groups())
                try:
                    self._send_json(200, handler(self.app, request))
                except ApiError as error:
                    self._send_json(error.status, {"error": error.message})
                except Exception:
                    traceback.print_exc()
                    self._send_json(500, {"error": "internal server error"})
                return
        if method == "GET" and self._send_static(url.path):
            return
        self._send_json(404, {"error": "not found"})

    def _read_body(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length") or 0)
            data = json.loads(self.rfile.read(length)) if length > 0 else {}
        except (ValueError, RecursionError):
            return {}
        return data if isinstance(data, dict) else {}

    def _send_static(self, path: str) -> bool:
        root = config.STATIC_DIR.resolve()
        name = unquote(path).lstrip("/") or "index.html"
        try:
            file = (root / name).resolve()
            file.relative_to(root)     # raises if the path escapes static/
            content = file.read_bytes()
        except (OSError, ValueError):
            return False
        kind = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        self._send(200, content, f"{kind}; charset=utf-8")
        return True

    def _send_json(self, status: int, payload) -> None:
        self._send(status, json.dumps(payload).encode(), "application/json")

    def _send(self, status: int, content: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        if status != 204:
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


def create_server(app: App, host: str, port: int) -> ThreadingHTTPServer:
    handler = type("Handler", (_Handler,), {"app": app})
    return ThreadingHTTPServer((host, port), handler)
