# MongoDB Atlas Vector Search — Voyage-4 Binary Quantization Benchmark

A direct pymongo benchmark for MongoDB Atlas Vector Search using Voyage-4 embeddings with binary quantization. Bypasses synthetic benchmark tools to measure real QPS, recall, and latency on your own data with real semantic filters.

## Results (M40 + 2×S60, 500K docs, Voyage-4 1024-dim binary)

| Scenario | Mode | numCandidates | Concurrency | QPS | Recall | P99 |
|----------|------|--------------|-------------|-----|--------|-----|
| No filter | HNSW binary | 2000 | 50 | 616 | 0.9863 | 180ms |
| 10% filter (`rating ≤ 2`) | HNSW binary | 1000 | 50 | 614 | 0.9883 | 182ms |
| 10% filter (`rating ≤ 2`) | Exact search | — | 100 | 600 | **1.0000** | 335ms |
| 62% filter (`verified + rating ≥ 4.5`) | HNSW binary | 2000 | 50 | 614 | 0.9863 | 178ms |

**Key finding:** For selective filters (<20% of documents), `--exact` delivers perfect recall (1.0) at equivalent QPS — no approximation needed.

---

## Prerequisites

- **MongoDB Atlas cluster:** M40 + 2×S60 High-CPU Search Nodes or larger, in the same AWS region as your benchmark client
- **Voyage AI API key:** Sign up at [voyageai.com](https://www.voyageai.com) — free tier includes 200M tokens (enough for ~1M average-length documents)
- **Python 3.9+**
- A benchmark client (EC2 or VM) in the **same AWS region** as your Atlas cluster to get realistic latency

---

## Setup

```bash
git clone https://github.com/<your-username>/mongodb-atlas-voyage4-benchmark
cd mongodb-atlas-voyage4-benchmark
pip install -r requirements.txt

export VOYAGE_API_KEY="pa-..."
export CONN_STR="mongodb+srv://<user>:<pass>@<cluster>.mongodb.net/?appName=<app>"
```

---

## Step 1 — Download the Dataset

This benchmark uses the [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) dataset (Sports & Outdoors category, ~3M reviews). You can substitute any JSONL file where each line has `title` and/or `text` fields.

```bash
pip install huggingface_hub

python3 -c "
from huggingface_hub import hf_hub_download
path = hf_hub_download(
    repo_id='McAuley-Lab/Amazon-Reviews-2023',
    filename='raw/review_categories/Sports_and_Outdoors.jsonl',
    repo_type='dataset',
    local_dir='/tmp/amazon_reviews'
)
print('Downloaded to:', path)
"
```

The JSONL is ~1.5 GB. Download once; the pipeline reads it from disk on every run.

---

## Step 2 — Embed, Load, and Index

```bash
python3 voyage_pipeline.py \
  --database vdb_voyage4_sports \
  --records 500000 \
  --batch-size 32 \
  --local-file /tmp/amazon_reviews/raw/review_categories/Sports_and_Outdoors.jsonl
```

This will:
1. Embed each review (title + text, truncated to 2048 chars) with `voyage-4`, `input_type="document"`
2. Store each document in Atlas with fields: `id`, `asin`, `rating`, `verified_purchase`, `embedding` (1024-dim float list)
3. Create a binary-quantized HNSW vector search index with `rating` and `verified_purchase` as filterable fields
4. Wait until the index is queryable before exiting

**Estimated time:** ~2 hours for 500K docs on Voyage free tier (rate limit: 6000 RPM)  
**Estimated tokens:** ~500K × 50 tokens avg ≈ 25M tokens

**The pipeline is resumable.** If it's interrupted, re-run the same command. It counts existing documents in the collection and fast-skips to the right offset in the JSONL without re-processing already-loaded records.

### Key flags

| Flag | Description |
|------|-------------|
| `--records N` | Stop after N records (default: 500,000) |
| `--batch-size 32` | Voyage batch size — use 32 to avoid response-size errors on the free tier |
| `--skip-embed` | Skip embedding; only (re-)create the search index |
| `--skip-index` | Skip index creation; only embed and load data |
| `--database NAME` | Atlas database name (default: `vdb_voyage4_sports`) |

---

## Step 3 — Run the Benchmark

### No filter — baseline throughput

```bash
python3 direct_benchmark.py \
  --conn-str "$CONN_STR" \
  --database vdb_voyage4_sports \
  --candidates 500,1000,2000,4000 \
  --concurrency 1,10,50,100 \
  --duration 30 \
  --label "No Filter"
```

### Selective filter — HNSW approximate (~10% of docs)

```bash
python3 direct_benchmark.py \
  --conn-str "$CONN_STR" \
  --database vdb_voyage4_sports \
  --filter '{"rating": {"$lte": 2.0}}' \
  --candidates 500,1000,2000 \
  --concurrency 1,10,50,100 \
  --label "10% Filter (rating<=2)"
```

### Selective filter — exact search (perfect recall, recommended for <20% selectivity)

```bash
python3 direct_benchmark.py \
  --conn-str "$CONN_STR" \
  --database vdb_voyage4_sports \
  --filter '{"rating": {"$lte": 2.0}}' \
  --exact \
  --concurrency 1,10,50,100 \
  --label "10% Filter Exact"
```

### Broad filter — HNSW approximate (~62% of docs)

```bash
python3 direct_benchmark.py \
  --conn-str "$CONN_STR" \
  --database vdb_voyage4_sports \
  --filter '{"verified_purchase": true, "rating": {"$gte": 4.5}}' \
  --candidates 500,1000,2000 \
  --concurrency 1,10,50,100 \
  --label "62% Filter (verified+rating>=4.5)"
```

### Key flags

| Flag | Description |
|------|-------------|
| `--candidates` | Comma-separated `numCandidates` values to sweep (controls recall vs speed tradeoff) |
| `--concurrency` | Comma-separated thread counts for QPS scaling test |
| `--duration 30` | Seconds per (numCandidates, concurrency) combination |
| `--filter '...'` | MQL filter JSON — applied to both query sampling and vector search |
| `--exact` | Use exact search instead of HNSW; best for selective filters (<20%) |
| `--num-queries 500` | Number of query vectors sampled from the collection |
| `--k 100` | Top-k neighbors to return (default: 100) |

---

## How Ground Truth is Computed

`direct_benchmark.py` computes ground truth at query time using `exact: true` vector search (exhaustive Hamming scan over the full binary index, followed by float32 rescore). This avoids reliance on pre-computed reference files and correctly measures recall for binary-quantized indexes against the true float32 ranking.

---

## Filter Strategy Guide

| Filter selectivity | Recommended mode | Expected recall | Expected QPS |
|-------------------|-----------------|-----------------|--------------|
| **< 20%** (selective) | `--exact` | 1.0000 | ~600 |
| **> 20%** (broad) | HNSW, `numCandidates=2000` | 0.98–0.99 | ~614 |

**Why exact search for selective filters?** When only 10% of documents match the filter (~50K out of 500K), Atlas can exhaustively scan all matching candidates in binary space in the same time as traversing the HNSW graph for the full collection. You get perfect recall with no approximation penalty.

---

## Why Not vectordbbench?

[vectordbbench](https://github.com/zilliztech/vectordbbench) is useful for comparing managed services on a standard workload, but it has limitations that make it unfair to binary quantization:

- **Stale ground truth:** The HDF5 reference files contain float32 embeddings from 2022 Cohere models. Recall is measured against these — not against the embeddings you actually indexed.
- **Synthetic filters:** The label field is a random integer 0–99. No production workload filters by random integers.
- **No model choice:** Locked to the pre-computed embeddings. You cannot use Voyage-4 or any other model.
- **Cohere 768D + binary quantization doesn't work:** Cohere's 2022 embeddings were not designed for binary quantization. The binary HNSW graph topology doesn't preserve float32 neighborhood structure, so recall hits a ceiling at ~0.93 regardless of `numCandidates`. We confirmed this with a direct pymongo test.

This benchmark solves all of these: fresh ground truth via exact search, semantic filters from real data, and Voyage-4 which is explicitly optimized for binary quantization.

---

## Index Schema

The vector search index created by `voyage_pipeline.py`:

```json
{
  "fields": [
    {
      "type": "vector",
      "path": "embedding",
      "numDimensions": 1024,
      "similarity": "cosine",
      "quantization": "binary"
    },
    { "type": "filter", "path": "rating" },
    { "type": "filter", "path": "verified_purchase" }
  ]
}
```

Binary quantization converts each float32 dimension to 1 bit (sign of value), reducing index memory from ~4096 bytes/vector to ~128 bytes/vector (32× reduction). Atlas automatically rescores the top-N binary candidates using the original float32 vectors before returning results — no client-side code required.

---

## Adapting to Your Own Data

To use your own dataset instead of Amazon Reviews:

1. Provide a JSONL file where each line is a JSON object with `title` and/or `text` fields.
2. Pass `--local-file /path/to/your.jsonl` to `voyage_pipeline.py`.
3. If your data has different filter fields, modify the `batch_meta` dict in `load_and_embed()` and the `index_def` in `create_index()`.
4. The embedding model (`voyage-4`) and index type (binary HNSW) work for any text domain.
