#!/usr/bin/env python3
"""
Voyage-4 embedding pipeline for MongoDB Atlas Vector Search benchmark.

1. Generates embeddings with voyage-4 (1024 dims, binary-quant optimized)
2. Loads into MongoDB Atlas with binary-quantized HNSW + filter fields
3. Creates search index and waits for it to be ready

The pipeline is resumable: if interrupted, it counts existing documents in the
collection and fast-skips to the right offset in the JSONL file without
re-parsing skipped lines.

Usage:
    export VOYAGE_API_KEY="pa-..."
    export CONN_STR="mongodb+srv://user:pass@cluster.mongodb.net/?appName=app"

    python3 voyage_pipeline.py \
        --database vdb_voyage4_sports \
        --records 500000 \
        --batch-size 32 \
        --local-file /path/to/Sports_and_Outdoors.jsonl

Estimated cost: 500K records x ~50 tokens avg = ~25M tokens (free tier: 200M)
Estimated time: ~2 hours for 500K docs (Voyage rate limit: 6000 RPM)
"""

import argparse
import os
import sys
import time
import json
import logging

import voyageai
from pymongo import MongoClient
from pymongo.operations import SearchIndexModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

VOYAGE_MODEL = "voyage-4"
EMBEDDING_DIM = 1024
VECTOR_FIELD = "embedding"
ID_FIELD = "id"
INDEX_NAME = "vector_index"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--database", default="vdb_voyage4_sports")
    p.add_argument("--collection", default="reviews")
    p.add_argument("--records", type=int, default=500_000)
    p.add_argument("--batch-size", type=int, default=32,
                   help="Voyage API batch size. Use 32 to avoid response-size errors on the free tier.")
    p.add_argument("--local-file", default=None,
                   help="Path to local JSONL file (required unless --skip-embed is set)")
    p.add_argument("--skip-embed", action="store_true",
                   help="Skip embedding step (data already in Atlas)")
    p.add_argument("--skip-index", action="store_true",
                   help="Skip index creation")
    return p.parse_args()


def make_text(record):
    """Concatenate title + text for embedding. Truncated to Voyage-4 max input."""
    parts = []
    if record.get("title"):
        parts.append(record["title"])
    if record.get("text"):
        parts.append(record["text"])
    return " ".join(parts).strip()[:2048]


def embed_batch(client, texts):
    """Embed a batch of texts with exponential-backoff retry on any transient error."""
    max_retries = 12
    for attempt in range(max_retries):
        try:
            result = client.embed(texts, model=VOYAGE_MODEL, input_type="document")
            return result.embeddings
        except Exception as e:
            if attempt < max_retries - 1:
                wait = min(2 ** attempt, 120)
                log.warning(f"Voyage API error (attempt {attempt+1}/{max_retries}): {e}. Retrying in {wait}s ...")
                time.sleep(wait)
            else:
                raise


def load_and_embed(voyage_client, mongo_col, args):
    existing_count = mongo_col.count_documents({})
    log.info(f"Loading from {args.local_file}, skipping first {existing_count:,} records ...")

    mongo_batch_size = max(args.batch_size * 8, 256)
    batch_texts = []
    batch_meta = []
    mongo_buffer = []
    total_inserted = 0
    total_tokens = 0

    with open(args.local_file, "r", encoding="utf-8") as f:
        # Fast skip: read lines without JSON parsing
        for i in range(existing_count):
            f.readline()
            if (i + 1) % 100_000 == 0:
                log.info(f"  Fast-skipped {i+1:,} / {existing_count:,} records ...")

        log.info(f"Skip done. Embedding from record {existing_count:,} ...")

        for idx, line in enumerate(f, start=existing_count):
            if idx >= args.records:
                break
            line = line.strip()
            if not line:
                continue

            record = json.loads(line)
            text = make_text(record)
            if not text:
                continue

            batch_texts.append(text)
            batch_meta.append({
                ID_FIELD: idx,
                "asin": record.get("asin", ""),
                "rating": float(record.get("rating", 0)),
                "verified_purchase": bool(record.get("verified_purchase", False)),
            })

            if len(batch_texts) >= args.batch_size:
                embeddings = embed_batch(voyage_client, batch_texts)
                total_tokens += sum(len(t.split()) for t in batch_texts)
                mongo_buffer.extend(
                    dict(meta, **{VECTOR_FIELD: emb})
                    for meta, emb in zip(batch_meta, embeddings)
                )
                total_inserted += len(batch_texts)
                batch_texts = []
                batch_meta = []

                if len(mongo_buffer) >= mongo_batch_size:
                    try:
                        mongo_col.insert_many(mongo_buffer, ordered=False)
                    except Exception as e:
                        log.warning(f"MongoDB insert error (continuing): {e}")
                    mongo_buffer = []

                total_in_db = existing_count + total_inserted
                if total_in_db % 10_000 < args.batch_size:
                    log.info(f"  Total in DB: {total_in_db:,} / {args.records:,} (~{total_tokens//1000}K tokens this run)")

    # Flush remaining voyage batch
    if batch_texts:
        embeddings = embed_batch(voyage_client, batch_texts)
        mongo_buffer.extend(
            dict(meta, **{VECTOR_FIELD: emb})
            for meta, emb in zip(batch_meta, embeddings)
        )
        total_inserted += len(batch_texts)

    # Flush remaining mongo buffer
    if mongo_buffer:
        try:
            mongo_col.insert_many(mongo_buffer, ordered=False)
        except Exception as e:
            log.warning(f"MongoDB insert error (continuing): {e}")

    log.info(f"Done. Inserted this run: {total_inserted:,}, total in DB: {existing_count + total_inserted:,}")
    return total_inserted


def create_index(col):
    log.info("Creating vector search index (binary quantization + filter fields) ...")

    index_def = {
        "fields": [
            {
                "type": "vector",
                "path": VECTOR_FIELD,
                "numDimensions": EMBEDDING_DIM,
                "similarity": "cosine",
                "quantization": "binary",
            },
            {"type": "filter", "path": "rating"},
            {"type": "filter", "path": "verified_purchase"},
        ]
    }

    # Drop existing index if present
    existing = list(col.list_search_indexes())
    for idx in existing:
        if idx.get("name") == INDEX_NAME:
            log.info(f"Dropping existing index '{INDEX_NAME}' ...")
            col.drop_search_index(INDEX_NAME)
            while True:
                remaining = [i for i in col.list_search_indexes() if i.get("name") == INDEX_NAME]
                if not remaining:
                    break
                log.info("  Waiting for index deletion ...")
                time.sleep(5)

    model = SearchIndexModel(definition=index_def, name=INDEX_NAME, type="vectorSearch")
    col.create_search_index(model)
    log.info("Index creation submitted. Waiting for it to become queryable ...")

    while True:
        indices = list(col.list_search_indexes())
        for idx in indices:
            if idx.get("name") == INDEX_NAME:
                status = idx.get("status", "unknown")
                queryable = idx.get("queryable", False)
                log.info(f"  Status: {status}, queryable: {queryable}")
                if queryable:
                    log.info("Index is ready!")
                    return
                if status == "FAILED":
                    raise RuntimeError(f"Index build FAILED: {idx}")
        time.sleep(15)


def main():
    args = parse_args()

    voyage_key = os.environ.get("VOYAGE_API_KEY")
    if not voyage_key and not args.skip_embed:
        print("ERROR: Set VOYAGE_API_KEY environment variable")
        sys.exit(1)

    conn_str = os.environ.get("CONN_STR")
    if not conn_str:
        print("ERROR: Set CONN_STR environment variable")
        sys.exit(1)

    client = MongoClient(conn_str)
    db = client[args.database]
    col = db[args.collection]

    log.info(f"Connected to Atlas. Database: {args.database}, Collection: {args.collection}")

    if not args.skip_embed:
        if not args.local_file:
            print("ERROR: --local-file is required. Download the JSONL first:")
            print("  See README.md Step 1 for the download command.")
            sys.exit(1)
        if not os.path.exists(args.local_file):
            print(f"ERROR: File not found: {args.local_file}")
            sys.exit(1)

        voyage_client = voyageai.Client(api_key=voyage_key)

        existing_count = col.count_documents({})
        if existing_count > 0:
            log.info(f"Collection already has {existing_count:,} documents — resuming from where we left off")
            remaining = args.records - existing_count
            if remaining <= 0:
                log.info("Target already reached, skipping embedding.")
                args.skip_embed = True
            else:
                log.info(f"Need {remaining:,} more records")

        if not args.skip_embed:
            col.create_index(ID_FIELD, unique=True)
            load_and_embed(voyage_client, col, args)
    else:
        count = col.count_documents({})
        log.info(f"Skipping embedding. Collection has {count:,} documents.")

    if not args.skip_index:
        create_index(col)
    else:
        log.info("Skipping index creation.")

    log.info("Pipeline complete. Run direct_benchmark.py to measure QPS/recall.")
    log.info(f"  --database {args.database} --collection {args.collection}")
    client.close()


if __name__ == "__main__":
    main()
