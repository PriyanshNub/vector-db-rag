"""All tunable settings in one place."""
from pathlib import Path

HOST = "0.0.0.0"
PORT = 8080

DEMO_DIMS = 16            # dimension of the built-in demo vectors
HNSW_M = 16               # max neighbours per node (layer 0 uses 2*M)
HNSW_EF_BUILD = 200       # beam width while building the graph
HNSW_EF_SEARCH = 50       # default beam width while searching

CHUNK_WORDS = 250         # document chunk size
CHUNK_OVERLAP = 30        # words shared between neighbouring chunks
DOC_MAX_DISTANCE = 0.7    # drop retrieved chunks farther than this (cosine)
DOC_BRUTE_FORCE_BELOW = 10  # tiny doc sets use exact search instead of HNSW
HYBRID_SEARCH = True        # combine keyword (BM25) and vector search
HYBRID_CANDIDATES = 20      # results taken from each search before merging

OLLAMA_HOST = "127.0.0.1"
OLLAMA_PORT = 11434
EMBED_MODEL = "nomic-embed-text"
GEN_MODEL = "llama3.2"

PROJECT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = PROJECT_DIR / "static"
DATA_DIR = PROJECT_DIR / "data"    # saved vectors and documents
SNAPSHOT_EVERY = 1000              # log records between snapshots
