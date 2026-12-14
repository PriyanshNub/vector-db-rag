"""Minimal client for a local Ollama server (https://ollama.com).

    ollama pull nomic-embed-text
    ollama pull llama3.2
"""
import json
import urllib.error
import urllib.request
from typing import List

from . import config


class OllamaClient:
    def __init__(self, host: str = config.OLLAMA_HOST, port: int = config.OLLAMA_PORT,
                 embed_model: str = config.EMBED_MODEL,
                 gen_model: str = config.GEN_MODEL) -> None:
        self.base = f"http://{host}:{port}"
        self.embed_model = embed_model
        self.gen_model = gen_model

    def _post(self, path: str, payload: dict, timeout: float) -> dict:
        req = urllib.request.Request(
            self.base + path, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())

    def is_available(self) -> bool:
        try:
            with urllib.request.urlopen(self.base + "/api/tags", timeout=2) as r:
                return r.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def embed(self, text: str) -> List[float]:
        """Embedding for ``text``; empty list if Ollama/model is unavailable."""
        try:
            data = self._post("/api/embeddings",
                              {"model": self.embed_model, "prompt": text}, timeout=30)
            return data.get("embedding", [])
        except (urllib.error.URLError, OSError, ValueError):
            return []

    def generate(self, prompt: str) -> str:
        """LLM completion; returns an ERROR string if Ollama is unavailable."""
        try:
            data = self._post("/api/generate",
                              {"model": self.gen_model, "prompt": prompt, "stream": False},
                              timeout=180)
            return data.get("response", "")
        except (urllib.error.URLError, OSError, ValueError):
            return "ERROR: Ollama unavailable. Run: ollama serve"
