"""End-to-end tests of the HTTP API, with a stand-in for Ollama."""
import json
import threading
import unittest
import urllib.error
import urllib.request

from vectordb.api import App, create_server
from vectordb.demo_data import load_demo
from vectordb.document_store import DocumentStore
from vectordb.vector_store import VectorStore


class FakeOllama:
    embed_model = "fake-embed"
    gen_model = "fake-gen"

    def __init__(self):
        self.online = True
        self.prompt = ""

    def is_available(self):
        return self.online

    def embed(self, text):
        return [1.0, float(len(text) % 3), 0.5] if self.online else []

    def generate(self, prompt):
        self.prompt = prompt
        return "an answer"


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.app = App(VectorStore(), DocumentStore(), FakeOllama())
        load_demo(self.app.vectors)
        self.server = create_server(self.app, "127.0.0.1", 0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def call(self, path, body=None, method=None):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.base + path, data=data, method=method)
        with urllib.request.urlopen(request, timeout=5) as response:
            return json.loads(response.read())

    def error_status(self, path, body=None):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.call(path, body)
        self.assertIn("error", json.loads(caught.exception.read()))
        return caught.exception.code

    def test_insert_search_delete(self):
        vector = [0.0] * 15 + [1.0]
        new_id = self.call("/insert", {"metadata": "x", "category": "cs",
                                       "embedding": vector})["id"]
        query = ",".join(map(str, vector))
        for algo in ("hnsw", "kdtree", "bruteforce"):
            result = self.call(f"/search?v={query}&k=1&algo={algo}")
            self.assertEqual(result["results"][0]["id"], new_id)
        self.assertEqual(self.call(f"/delete/{new_id}", method="DELETE"), {"ok": True})
        self.assertEqual(len(self.call("/items")), 20)

    def test_bad_input_is_rejected(self):
        self.assertEqual(self.error_status("/search?v=1,2"), 400)
        self.assertEqual(self.error_status("/benchmark?v=1,2"), 400)
        self.assertEqual(self.error_status("/insert", {"metadata": "x", "embedding": "nan"}), 400)
        self.assertEqual(self.error_status("/doc/insert", {"title": "t", "text": "   "}), 400)
        self.assertEqual(self.error_status("/doc/ask", {}), 400)

    def test_rag_flow(self):
        text = " ".join(f"word{i}" for i in range(600))
        added = self.call("/doc/insert", {"title": "Notes", "text": text})
        self.assertEqual(added["chunks"], 3)
        self.assertEqual(self.call("/doc/list")[0]["title"], "Notes [1/3]")

        reply = self.call("/doc/ask", {"question": "what?", "k": 2})
        self.assertEqual(reply["answer"], "an answer")
        self.assertEqual(len(reply["contexts"]), 2)
        self.assertIn("Question: what?", self.app.ollama.prompt)

    def test_ollama_offline_stores_nothing(self):
        self.app.ollama.online = False
        self.assertEqual(self.error_status("/doc/insert", {"title": "t", "text": "hi"}), 503)
        self.assertEqual(self.error_status("/doc/ask", {"question": "hi"}), 503)
        self.assertEqual(self.call("/doc/list"), [])


if __name__ == "__main__":
    unittest.main()
