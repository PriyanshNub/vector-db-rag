#!/usr/bin/env python3
"""Bulk-load random 16-D vectors into the demo VectorDB so the algorithm
comparison runs at a scale where the index structures actually matter.

    python3 tools/load_vectors.py            # 10,000 uniform vectors (about a minute)
    python3 tools/load_vectors.py -n 50000      # takes several minutes
    python3 tools/load_vectors.py --clustered

The server saves what it receives, so the vectors are still there after a restart
and running this again adds more. To start over, stop the server and delete data/.
"""
import argparse, http.client, json, random, time

CATS = ["cs", "math", "food", "sports"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=10000, help="vectors to insert")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--clustered", action="store_true",
                    help="4 gaussian clusters instead of uniform noise")
    a = ap.parse_args()

    random.seed(a.seed)
    conn = http.client.HTTPConnection(a.host, a.port)   # one keep-alive connection
    centers = [[random.random() for _ in range(16)] for _ in range(4)]

    t0 = time.time()
    for i in range(a.n):
        if a.clustered:
            c = centers[i % 4]
            v = [round(min(1.0, max(0.0, c[j] + random.gauss(0, 0.18))), 4) for j in range(16)]
        else:
            v = [round(random.random(), 4) for _ in range(16)]
        body = json.dumps({"metadata": f"v{i}", "category": CATS[i % 4], "embedding": v})
        conn.request("POST", "/insert", body, {"Content-Type": "application/json"})
        conn.getresponse().read()
        if (i + 1) % 10000 == 0:
            el = time.time() - t0
            print(f"  {i+1:>7,} inserted  ({el:5.1f}s, {(i+1)/el:,.0f}/s)")
    print(f"done: {a.n:,} vectors in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
