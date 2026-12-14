#!/usr/bin/env python3
"""Recall and latency benchmark:  python3 benchmark.py

Sweeps HNSW's M and ef and compares it with brute force and the KD-tree.
Runs on its own; the server does not need to be running.
"""
import argparse
import csv
import platform

from vectordb import config
from vectordb.distance import METRICS
from vectordb.evaluation import make_vectors, run_sweep

COLUMNS = ["index", "M", "ef", "recall", "p50_ms", "p95_ms", "build_s"]


def positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="VectorDB recall/latency benchmark")
    p.add_argument("-n", type=positive, default=5000, help="vectors in the index")
    p.add_argument("--dims", type=positive, default=32)
    p.add_argument("--queries", type=positive, default=200)
    p.add_argument("-k", type=positive, default=10)
    p.add_argument("--metric", choices=list(METRICS), default="cosine")
    p.add_argument("--clusters", type=int, default=20, help="0 = uniform random data")
    p.add_argument("--m", type=int, nargs="+", default=[8, 16, 32], help="HNSW M values (2 or more)")
    p.add_argument("--ef", type=positive, nargs="+", default=[10, 20, 50, 100, 200])
    p.add_argument("--ef-build", type=positive, default=config.HNSW_EF_BUILD)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--csv", help="also write the results to this file")
    args = p.parse_args()
    if min(args.m) < 2:
        p.error("--m values must be 2 or more")
    return args


def show(row: dict) -> None:
    blank = lambda value: "-" if value is None else value
    print(f"{row['index']:<11}{blank(row['M']):>4}{blank(row['ef']):>6}"
          f"{row['recall']:>10.3f}{row['p50_ms']:>10.2f}{row['p95_ms']:>10.2f}"
          f"{row['build_s']:>10.1f}", flush=True)


def main() -> None:
    args = parse_args()
    sample, vectors = make_vectors(args.n, args.dims, args.clusters, args.seed)
    queries = sample(args.queries)

    data = f"{args.clusters} clusters" if args.clusters else "uniform"
    print(f"{args.n:,} vectors | {args.dims} dims | {data} | {args.metric} | "
          f"{args.queries} queries | k={args.k} | seed={args.seed} | "
          f"Python {platform.python_version()} on {platform.machine()}\n")
    print(f"{'index':<11}{'M':>4}{'ef':>6}{'recall@k':>10}{'p50 ms':>10}"
          f"{'p95 ms':>10}{'build s':>10}")

    rows = []

    def report(row: dict) -> None:
        rows.append(row)
        show(row)

    run_sweep(vectors, queries, args.k, METRICS[args.metric], args.m, args.ef,
              args.ef_build, report)

    if args.csv:
        with open(args.csv, "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nsaved {args.csv}")


if __name__ == "__main__":
    main()
