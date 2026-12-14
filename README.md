# VectorDB — Build a Vector Database from Scratch in Python

A fully working **Vector Database** built from scratch in Python with a web UI.  
Implements **HNSW**, **KD-Tree**, and **Brute Force** search algorithms side-by-side, plus a **RAG pipeline** powered by a local LLM via Ollama.

> Built as an educational project to show how production vector databases like Pinecone, Weaviate, and Chroma actually work under the hood.

---

## What This Project Does

| Feature | Description |
|---|---|
| **3 Search Algorithms** | HNSW (production-grade), KD-Tree, Brute Force — run all three and compare speed |
| **3 Distance Metrics** | Cosine similarity, Euclidean distance, Manhattan distance |
| **16D Demo Vectors** | 20 pre-loaded semantic vectors across 4 categories (CS, Math, Food, Sports) |
| **2D PCA Scatter Plot** | Live visualization of semantic space — watch clusters form |
| **Real Document Embedding** | Paste any text → Ollama embeds it with `nomic-embed-text` (768D) |
| **RAG Pipeline** | Ask questions about your documents → HNSW retrieves context → local LLM answers |
| **Full REST API** | CRUD endpoints: insert, delete, search, benchmark, hnsw-info |

---

## How It Works

```
Your Text
    │
    ▼
Ollama (nomic-embed-text)          ← converts text to a 768-dimensional vector
    │
    ▼
HNSW Index (Python)                ← indexes the vector in a multilayer graph
    │
    ▼
Semantic Search                    ← finds nearest neighbors in vector space
    │
    ▼
Ollama (llama3.2)                  ← reads retrieved chunks, generates an answer
    │
    ▼
Answer
```

**HNSW (Hierarchical Navigable Small World)** is the same algorithm used by Pinecone, Weaviate, Chroma, and Milvus. It builds a multilayer graph where each layer is progressively sparser — searches start at the top layer and zoom in, achieving O(log N) complexity instead of O(N) for brute force.

---

## Prerequisites

- **Python 3.9 or newer.** No `pip install` needed: only the standard library is used.
- **Ollama** (optional), for the Documents and Ask AI tabs.

---

## Setup

### Step 1 — Get the code

```bash
git clone https://github.com/PriyanshNub/vector-db-rag.git
cd vector-db-rag
```

### Step 2 — Install Ollama (optional)

Download it from **https://ollama.com**, then pull the two models:

```bash
ollama pull nomic-embed-text   # ~274 MB, embeddings
ollama pull llama3.2           # ~2 GB, answers
```

8 GB of RAM is recommended.

### Step 3 — Run

```bash
python3 main.py                # on Windows: python main.py
```

You should see:

```
=== VectorDB Engine ===
http://localhost:8080
20 demo vectors | 16 dims | HNSW+KD-Tree+BruteForce
Ollama: ONLINE
  embed model: nomic-embed-text  gen model: llama3.2
```

Open **http://localhost:8080** in your browser. Use `--port 8081` if 8080 is taken.

Everything you add is saved in `data/` and is still there after a restart. To start over, stop the server and delete that folder.

---

## Using the Application

### Tab 1: Search (Demo Vectors)

- Type any concept in the search box: `binary tree`, `sushi`, `basketball`, `calculus`
- Choose your algorithm: **HNSW**, **KD-Tree**, or **Brute Force**
- Choose distance metric: **Cosine**, **Euclidean**, or **Manhattan**
- Click **⚡ SEARCH** — results appear with distances, the matching point glows on the scatter plot
- Click **▶ COMPARE ALL ALGOS** to run all 3 algorithms and compare their speed

**The scatter plot** shows all 20 vectors projected to 2D using PCA. Notice how the 4 semantic categories (CS, Math, Food, Sports) form distinct clusters — this is what "semantic similarity" looks like visually.

### Tab 2: Documents (Real Embeddings)

This uses Ollama to generate **real 768-dimensional embeddings** from any text.

1. Type a title (e.g., `Operating Systems Notes`)
2. Paste any text — lecture notes, textbook paragraphs, Wikipedia articles
3. Click **⚡ EMBED & INSERT**
4. Long documents are automatically split into overlapping 250-word chunks
5. Each chunk gets its own embedding and is stored in a separate HNSW index

### Tab 3: Ask AI (RAG Pipeline)

1. Make sure you have inserted some documents in Tab 2 first
2. Type a question about your documents
3. Click **🤖 ASK AI**

What happens behind the scenes:
```
1. Your question → embedded with nomic-embed-text (768D vector)
2. HNSW search → finds 3 most semantically similar chunks
3. Retrieved chunks → sent as context to llama3.2
4. llama3.2 → generates an answer based only on your documents
```

The answer streams in with a typewriter effect. Click the **context chips** to see exactly which chunks the AI used.

---

## REST API Reference

The server exposes a full REST API at `http://localhost:8080`.

### Demo Vector Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/search?v=f1,f2,...&k=5&metric=cosine&algo=hnsw` | K-NN search |
| `POST` | `/insert` | Insert a demo vector |
| `DELETE` | `/delete/:id` | Delete by ID |
| `GET` | `/items` | List all demo vectors |
| `GET` | `/benchmark?v=...&k=5&metric=cosine` | Compare all 3 algorithms |
| `GET` | `/hnsw-info` | HNSW graph structure and layer stats |
| `GET` | `/stats` | Database statistics |

### Document & RAG Endpoints

| Method | Endpoint | Body | Description |
|---|---|---|---|
| `POST` | `/doc/insert` | `{"title":"...","text":"..."}` | Embed and store document |
| `GET` | `/doc/list` | — | List all stored documents |
| `DELETE` | `/doc/delete/:id` | — | Delete document chunk |
| `POST` | `/doc/ask` | `{"question":"...","k":3}` | RAG: retrieve + generate |
| `POST` | `/doc/search` | `{"question":"...","k":3}` | Retrieve chunks only |
| `GET` | `/status` | — | Ollama status and model info |

### Example: Search via curl

```bash
curl "http://localhost:8080/search?v=0.9,0.8,0.7,0.6,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1&k=3&metric=cosine&algo=hnsw"
```

### Example: Ask a question via curl

```bash
curl -X POST http://localhost:8080/doc/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What is dynamic programming?","k":3}'
```

---

## Project Structure

```
VectorDB/
├── main.py                  ← start here: builds the app and runs the server
├── benchmark.py             ← recall and latency benchmark
├── vectordb/
│   ├── config.py            ← every tunable setting
│   ├── models.py            ← VectorItem, DocItem
│   ├── distance.py          ← cosine, euclidean, manhattan
│   ├── indexes/             ← the search algorithms, one per file
│   │   ├── brute_force.py
│   │   ├── kd_tree.py
│   │   └── hnsw.py
│   ├── vector_store.py      ← demo vectors, kept in all three indexes
│   ├── document_store.py    ← real embeddings for documents
│   ├── bm25.py              ← keyword search
│   ├── fusion.py            ← merges keyword and vector results
│   ├── persistence.py       ← write-ahead log and snapshots
│   ├── demo_data.py         ← the 20 built-in vectors
│   ├── chunking.py          ← splits long text
│   ├── ollama.py            ← talks to the local Ollama server
│   ├── rag.py               ← chunk → embed → retrieve → prompt
│   ├── evaluation.py        ← recall@k and latency measurement
│   └── api/                 ← HTTP layer
│       ├── server.py        ← routing, JSON, static files
│       ├── vector_routes.py
│       ├── document_routes.py
│       ├── system_routes.py
│       ├── params.py        ← input parsing
│       └── context.py       ← App and Request
├── static/                  ← frontend: index.html, css/, js/
├── tests/                   ← python3 -m unittest
├── tools/load_vectors.py    ← bulk-load random vectors for benchmarking
└── legacy_cpp/              ← the original C++ version, no longer used
```

Dependencies point one way: `api` → `rag` and stores → `indexes` → `distance` and `models`.

### Where to make a change

| To change… | Edit |
|---|---|
| Ports, models, chunk size, HNSW parameters | `vectordb/config.py` |
| Add a distance metric | `vectordb/distance.py` (add it to `METRICS`, and to the dropdown in `static/index.html`) |
| Add an endpoint | a `*_routes.py` file in `vectordb/api/` |
| The LLM prompt | `vectordb/rag.py` |

### Speed

Python is much slower than the old C++ version, roughly 1–15 ms per search on 10,000 vectors. The comparison between algorithms still holds: Brute Force grows with the number of vectors, while HNSW barely does. Loading 10,000 vectors takes about a minute:

```bash
python3 tools/load_vectors.py          # while the server is running
```

---

## Hybrid Search

Document questions are answered from two searches:

- **Vector search** matches by meaning.
- **BM25 keyword search** matches exact words such as names or error codes, which embeddings can miss.

Their scales are unrelated, so the results are merged by position using reciprocal rank fusion. Set `HYBRID_SEARCH = False` in `vectordb/config.py` to compare with vector search alone.

---

## Persistence

| File in `data/` | Contents |
|---|---|
| `*.log` | One line per insert or delete, flushed to disk **before** the change is applied |
| `*.snapshot` | The full state, including the HNSW graph links |

On startup the snapshot is loaded and the log is replayed on top of it. A snapshot is saved every 1,000 changes and when you stop the server with Ctrl+C, and then the log is cleared. It is written to a temporary file and renamed, so a crash never leaves a half-written snapshot. A half-written last log line is discarded.

---

## Benchmark

Measures recall@k (share of the true nearest neighbours found, with brute force as ground truth) and p50/p95 latency across HNSW `M` and `ef` values. The server does not need to be running.

```bash
python3 benchmark.py                          # 5,000 clustered vectors, 32 dims (about 90 s)
python3 benchmark.py --clusters 0             # uniform random data
python3 benchmark.py --metric euclidean --m 16 --ef 50 100 --csv results.csv
python3 benchmark.py --help                   # all options
```

---

## Algorithm Deep Dive

### HNSW (Hierarchical Navigable Small World)

Nodes are inserted into a multilayer graph. Each node randomly gets assigned a maximum layer. Layer 0 has all nodes with many connections; higher layers have fewer nodes (exponentially fewer) with longer-range connections.

**Insert:** Start at the top layer, greedily find the nearest node, drop a layer, repeat. At each layer from your assigned max down to 0, run a beam search (ef_construction=200) and connect to up to M neighbors bidirectionally. A candidate is kept only if it is closer to the new node than to any neighbor already chosen (the paper's heuristic), so links point in different directions and clusters stay connected.

**Search:** Same greedy descent from top layer. At layer 0, expand to ef nearest candidates using a priority queue.

**Why it's fast:** The upper layers act like a highway — you quickly get to the right neighborhood, then zoom in at layer 0.

### KD-Tree (K-Dimensional Tree)

Binary space partitioning. Each node splits space along one dimension (cycling through all dimensions). Search prunes entire subtrees when the closest possible point in that subtree can't beat the current best — the "ball within hyperslab" check.

**Weakness:** Degrades with high dimensions (curse of dimensionality). Works well for ≤20D, becomes close to brute force at 768D.

### Why HNSW Wins at High Dimensions

KD-Tree pruning relies on axis-aligned distance bounds. In high dimensions, almost all the space is near the boundary of the hypersphere — no subtrees get pruned. HNSW's graph-based approach doesn't have this problem.

---

## Common Issues

| Problem | Fix |
|---|---|
| `Ollama: OFFLINE` in header | Run `ollama serve` in a terminal |
| Embedding takes forever | Ollama is downloading the model on first use, wait 2 min |
| Port 8080 already in use | `python3 main.py --port 8081`. If the other program is this server, give the second one its own `--data-dir`: two servers must not share one |
| LLM answer is slow | Normal: llama3.2 takes 10–30s on a laptop CPU |

### Use a Smaller/Faster LLM

```bash
ollama pull llama3.2:1b
```

Then set `GEN_MODEL = "llama3.2:1b"` in `vectordb/config.py` and restart.

---

## License

MIT — use this however you want.
