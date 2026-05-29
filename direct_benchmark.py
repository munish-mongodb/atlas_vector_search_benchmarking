#!/usr/bin/env python3
"""
Direct pymongo QPS/recall benchmark for MongoDB Atlas Vector Search.

Bypasses vectordbbench entirely. Samples query vectors from the collection,
computes ground truth with exact search, then measures QPS and recall at
multiple numCandidates and concurrency levels.

Supports optional MQL filters for filtered vector search benchmarks.
For selective filters (<20% of docs), use --exact for perfect recall at
equivalent QPS.

Usage:
    # No filter
    python3 direct_benchmark.py --conn-str "$CONN_STR" --database mydb

    # With filter (JSON MQL expression)
    python3 direct_benchmark.py --conn-str "$CONN_STR" --database mydb \
        --filter '{"rating": {"$lte": 2.0}}'

    # Exact search (best for selective filters <20%)
    python3 direct_benchmark.py --conn-str "$CONN_STR" --database mydb \
        --filter '{"rating": {"$lte": 2.0}}' --exact
"""

import argparse
import json
import time
import threading
import random
import statistics
from concurrent.futures import ThreadPoolExecutor

from pymongo import MongoClient


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--conn-str", required=True)
    p.add_argument("--database", default="vdb_voyage4_sports")
    p.add_argument("--collection", default="reviews")
    p.add_argument("--vector-field", default="embedding")
    p.add_argument("--id-field", default="id")
    p.add_argument("--index-name", default="vector_index")
    p.add_argument("--k", type=int, default=100)
    p.add_argument("--num-queries", type=int, default=500,
                   help="Query vectors sampled from the collection")
    p.add_argument("--gt-candidates", type=int, default=10000,
                   help="numCandidates for ground truth computation (ignored when --exact is set)")
    p.add_argument("--candidates", default="500,1000,2000,4000",
                   help="Comma-separated numCandidates values to sweep")
    p.add_argument("--concurrency", default="1,10,50,100",
                   help="Comma-separated concurrency levels")
    p.add_argument("--duration", type=int, default=30,
                   help="Seconds per concurrency level")
    p.add_argument("--filter", default=None, dest="mql_filter",
                   help='Optional MQL filter JSON, e.g. \'{"rating": {"$lte": 2.0}}\'')
    p.add_argument("--exact", action="store_true",
                   help="Use exact search (pre-filter then exhaustive scan). Best for selective filters (<20%%)")
    p.add_argument("--label", default=None,
                   help="Label for this run (printed in header)")
    return p.parse_args()


def sample_query_vectors(collection, vector_field, n, mql_filter=None):
    match = mql_filter or {}
    pipeline = [
        {"$match": match},
        {"$sample": {"size": n}},
        {"$project": {"_id": 0, vector_field: 1}},
    ]
    print(f"Sampling {n} query vectors" + (f" (filter: {match})" if match else "") + " ...")
    docs = list(collection.aggregate(pipeline))
    vectors = [d[vector_field] for d in docs]
    print(f"  Got {len(vectors)} vectors")
    return vectors


def vector_search(collection, query, num_candidates, k, vector_field, id_field, index_name, mql_filter=None, exact=False):
    vs = {
        "queryVector": query,
        "path": vector_field,
        "index": index_name,
        "limit": k,
    }
    if exact:
        vs["exact"] = True
    else:
        vs["numCandidates"] = num_candidates
    if mql_filter:
        vs["filter"] = mql_filter

    pipeline = [
        {"$vectorSearch": vs},
        {"$project": {"_id": 0, id_field: 1}},
    ]
    return [doc[id_field] for doc in collection.aggregate(pipeline)]


def compute_ground_truth(collection, queries, gt_candidates, k, vector_field, id_field, index_name, mql_filter=None):
    label = f" (filter: {mql_filter})" if mql_filter else ""
    print(f"Computing ground truth with exact search{label} ...")
    gt = []
    for i, q in enumerate(queries):
        ids = vector_search(collection, q, gt_candidates, k, vector_field, id_field, index_name, mql_filter, exact=True)
        gt.append(set(ids))
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(queries)} done")
    print("  Ground truth ready")
    return gt


def recall_at_k(results, ground_truth):
    if not ground_truth:
        return 0.0
    return len(set(results) & ground_truth) / len(ground_truth)


def run_qps_test(collection, queries, ground_truth, num_candidates, k,
                 vector_field, id_field, index_name, concurrency, duration_s, mql_filter=None, exact=False):
    query_count = len(queries)
    results_lock = threading.Lock()
    completed = []
    latencies = []
    recalls = []
    stop_event = threading.Event()

    def worker():
        local_idx = random.randrange(query_count)
        while not stop_event.is_set():
            q = queries[local_idx % query_count]
            gt = ground_truth[local_idx % query_count]
            local_idx += 1

            t0 = time.perf_counter()
            ids = vector_search(collection, q, num_candidates, k, vector_field, id_field, index_name, mql_filter, exact)
            elapsed_ms = (time.perf_counter() - t0) * 1000

            r = recall_at_k(ids, gt)
            with results_lock:
                completed.append(1)
                latencies.append(elapsed_ms)
                recalls.append(r)

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(worker) for _ in range(concurrency)]
        time.sleep(duration_s)
        stop_event.set()
        for f in futures:
            try:
                f.result(timeout=5)
            except Exception:
                pass

    total = len(completed)
    qps = total / duration_s
    mean_recall = statistics.mean(recalls) if recalls else 0
    latencies_sorted = sorted(latencies)
    p50 = statistics.median(latencies) if latencies else 0
    p99_idx = min(int(0.99 * len(latencies_sorted)), len(latencies_sorted) - 1)
    p99 = latencies_sorted[p99_idx] if latencies_sorted else 0

    return qps, mean_recall, p50, p99


def main():
    args = parse_args()
    candidates_list = [int(x) for x in args.candidates.split(",")]
    concurrency_list = [int(x) for x in args.concurrency.split(",")]
    mql_filter = json.loads(args.mql_filter) if args.mql_filter else None

    client = MongoClient(args.conn_str)
    col = client[args.database][args.collection]

    total = col.count_documents({})
    filtered = col.count_documents(mql_filter) if mql_filter else total
    label = args.label or (str(mql_filter) if mql_filter else "No filter")

    print(f"\n{'='*70}")
    print(f"  Run: {label}")
    print(f"  Collection: {args.database}.{args.collection} ({total:,} total docs)")
    if mql_filter:
        print(f"  Filter matches: {filtered:,} docs ({100*filtered/total:.1f}% selectivity)")
    print(f"{'='*70}\n")

    queries = sample_query_vectors(col, args.vector_field, args.num_queries, mql_filter)
    gt = compute_ground_truth(col, queries, args.gt_candidates, args.k,
                              args.vector_field, args.id_field, args.index_name, mql_filter)

    print(f"\nWarmup (concurrency=1, 5s) ...")
    run_qps_test(col, queries, gt, candidates_list[0], args.k,
                 args.vector_field, args.id_field, args.index_name, 1, 5, mql_filter, args.exact)
    print("Warmup done.\n")

    print(f"{'numCandidates':>14} | {'Concurrency':>11} | {'QPS':>8} | {'Recall':>8} | {'P50 ms':>8} | {'P99 ms':>8}")
    print("-" * 75)

    rows = []
    if args.exact:
        for conc in concurrency_list:
            qps, recall, p50, p99 = run_qps_test(
                col, queries, gt, 0, args.k,
                args.vector_field, args.id_field, args.index_name,
                conc, args.duration, mql_filter, exact=True
            )
            rows.append((0, conc, qps, recall, p50, p99))
            print(f"{'exact':>14} | {conc:>11} | {qps:>8.1f} | {recall:>8.4f} | {p50:>8.1f} | {p99:>8.1f}")
    else:
        for nc in candidates_list:
            for conc in concurrency_list:
                qps, recall, p50, p99 = run_qps_test(
                    col, queries, gt, nc, args.k,
                    args.vector_field, args.id_field, args.index_name,
                    conc, args.duration, mql_filter, exact=False
                )
                rows.append((nc, conc, qps, recall, p50, p99))
                print(f"{nc:>14} | {conc:>11} | {qps:>8.1f} | {recall:>8.4f} | {p50:>8.1f} | {p99:>8.1f}")

    print(f"\n## Best results (recall >= 0.98) — {label}:")
    best = [r for r in sorted(rows, key=lambda r: -r[2]) if r[3] >= 0.98]
    if best:
        for nc, conc, qps, recall, p50, p99 in best[:5]:
            nc_str = "exact" if nc == 0 else str(nc)
            print(f"  numCandidates={nc_str}, concurrency={conc}: {qps:.1f} QPS, recall={recall:.4f}, p99={p99:.1f}ms")
    else:
        print("  None achieved recall >= 0.98")

    client.close()


if __name__ == "__main__":
    main()
