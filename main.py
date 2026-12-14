#!/usr/bin/env python3
"""VectorDB server entry point:  python3 main.py"""
import argparse
from pathlib import Path

from vectordb import config
from vectordb.api import App, create_server
from vectordb.demo_data import load_demo
from vectordb.document_store import DocumentStore
from vectordb.ollama import OllamaClient
from vectordb.persistence import Journal
from vectordb.vector_store import VectorStore


def load_data(app: App, data_dir: Path) -> None:
    """Recover saved data; a first run starts with the demo vectors."""
    if not app.vectors.open(Journal(data_dir, "vectors")):
        load_demo(app.vectors)
    app.documents.open(Journal(data_dir, "documents"))


def main() -> None:
    parser = argparse.ArgumentParser(description="VectorDB server")
    parser.add_argument("--host", default=config.HOST)
    parser.add_argument("--port", type=int, default=config.PORT)
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    args = parser.parse_args()

    app = App(VectorStore(), DocumentStore(), OllamaClient())
    try:                               # claim the port before touching the data
        server = create_server(app, args.host, args.port)
    except OSError as error:
        raise SystemExit(f"Cannot listen on port {args.port}: {error.strerror}. "
                         "Is another server already running?")
    load_data(app, args.data_dir)

    ollama_up = app.ollama.is_available()
    print("=== VectorDB Engine ===")
    print(f"http://localhost:{args.port}")
    print(f"{len(app.vectors)} vectors | {app.vectors.dims} dims | "
          "HNSW+KD-Tree+BruteForce")
    print(f"{len(app.documents)} document chunks | data saved in {args.data_dir}")
    print("Ollama:", "ONLINE" if ollama_up else "OFFLINE (install from ollama.com)")
    if ollama_up:
        print(f"  embed model: {app.ollama.embed_model}  gen model: {app.ollama.gen_model}",
              flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
    finally:
        server.server_close()
        app.vectors.checkpoint()
        app.documents.checkpoint()


if __name__ == "__main__":
    main()
