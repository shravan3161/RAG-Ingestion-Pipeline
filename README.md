# RAG Ingestion Pipeline

Resumable document ingestion and grounded Retrieval-Augmented Generation (RAG) pipeline over **100 synthetic documents** in a **University Course Catalog & Academic Rules** domain (`DOC-001` to `DOC-100`).

Built without heavy orchestration frameworks so every component—SQLite state transitions, overlapping contextual chunking, bounded retries, hybrid retrieval fusion, citation tracing, and abstention guardrails—can be inspected, tested, and modified independently.

---

## Architecture

![RAG Ingestion Pipeline Architecture](assets/architecture.jpg)

```
  100 Synthetic Docs (DOC-001..DOC-100) + manifest.json
                 │
                 ▼
      data/generate_docs.py
                 │
                 ▼
         src/worker.py  ──(--stop-after 60, --shuffle, fault flags)──┐
                 │                                                    │
    ┌────────────┴─────────────┐                                      │
    ▼                          ▼                                      ▼
src/chunker.py          src/embeddings.py                      src/db.py (SQLite WAL)
Overlapping chunks      Deterministic 384-d                    - documents (status, hash, attempts, last_error)
(95 words, 20 overlap)  vectors + exact cache                  - chunks (UNIQUE(doc_id, chunk_index))
+ context headers       + Transient/Permanent faults           - ingestion_runs audit log
                                                                      │
                                                                      │ JOIN WHERE d.status = 'done'
                                                                      ▼
                                                              src/retriever.py
                                                         BM25 + Dense Cosine -> RRF (k=60)
                                                                      │
                                                                      ▼
                                                                src/rag.py
                                                    Explicit ID + coverage + confidence gates
                                                     ├─ Supported   -> Cited Answer [DOC-XXX:idx]
                                                     └─ Unsupported -> Strict Abstention
```

### Key Components

| Module | Responsibility |
| :--- | :--- |
| [data/generate_docs.py](data/generate_docs.py) | Deterministically generates 100 synthetic docs (70 course syllabi across `CS`, `STAT`, `MATH`, `PHYS`, `ECON`, plus 30 policy memos `POL-01`–`POL-30`) and 20 labeled evaluation queries in `data/eval_set.jsonl`. |
| [src/db.py](src/db.py) | Atomic SQLite WAL persistence (`PipelineDB`) tracking `pending`, `processing`, `done`, and `failed` states, SHA-256 content hashes, retry counts, `ingestion_runs`, and `UNIQUE(doc_id, chunk_index)` deduplication. |
| [src/chunker.py](src/chunker.py) | Splits each ~134–206 word document into 95-word chunks with 20-word overlap and prepends `[doc_id \| Category \| Title]` context headers. |
| [src/embeddings.py](src/embeddings.py) | Unified `EmbeddingGateway` computing deterministic 384-dim L2-normalized feature-hashed vectors (word stems, bigrams, char 3-grams) with SHA-256 response caching and simulated `TransientAPIError` (`429`/`503`) & `PermanentAPIError` (`400`) faults. |
| [src/worker.py](src/worker.py) | Resumable ingestion worker supporting `--stop-after`, `--shuffle`, crash recovery (`reset_interrupted_processing`), bounded exponential backoff retries, and non-blocking permanent failure logging. |
| [src/retriever.py](src/retriever.py) | Hybrid retriever querying strictly `status='done'` chunks, combining BM25 and dense cosine similarity via Reciprocal Rank Fusion (`k=60`). |
| [src/rag.py](src/rag.py) | Grounded answer builder enforcing explicit ID presence (`CS-301`, `BIO-499`), content coverage (`>= 0.45`), and score thresholds before synthesizing cited answers `[DOC-XXX:chunk_index]`. |

---

## Setup & Commands

```bash
pip install -r requirements.txt
```

*(Note on Windows: if `python` points to the Microsoft Store alias, invoke Python via `py`.)*

### 1. Generate & Validate the 100 Synthetic Documents
```bash
py data/generate_docs.py
py scripts/validate_data.py
```

### 2. Run the Full End-to-End Demo (60/40 Stop-Resume, Retries, Citations & Abstention)
```bash
py scripts/run_demo.py
```

### 3. Run the Resumable Worker Manually via CLI
```bash
# Stop deliberately after 60 documents while simulating transient & permanent errors
py -m src.worker --db-path data/pipeline.db --stop-after 60 --transient-doc DOC-010=2 --permanent-fail-doc DOC-020

# Restart and process ONLY the remaining 40 unfinished documents (zero duplicates)
py -m src.worker --db-path data/pipeline.db
```

### 4. Run Automated Tests & Evaluation
```bash
py -m pytest -v
py scripts/eval_rag.py
```

---

## Fault Tolerance, Resume & RAG Isolation Guarantees

1. **Idempotent Registration & Content-Hash Tracking:** Re-running registration leaves unchanged `done` and `failed` rows untouched; modifying a document invalidates its stale chunks and re-queues only that `doc_id`.
2. **Crash & Random-Order Resilience:** Progress is keyed by `doc_id` rather than list offset, so stopping after 60 docs and resuming—even after shuffling input order—processes only the remaining 40 documents with `duplicate_chunk_pairs = 0`. Any rows left in `processing` by a hard kill are automatically reverted to `pending` on startup.
3. **Bounded Retries vs. Permanent Failures:**
   - `TransientAPIError` (`429`/`503`) retries with bounded exponential backoff up to `max_retries` (default `3`), marking the doc `failed` once exhausted.
   - `PermanentAPIError` (`400`) records `status='failed'` and `last_error` on attempt 1 without wasting retries or blocking subsequent documents.
4. **Zero Failed-Doc Leakage:** `HybridRetriever` loads chunks via `JOIN documents WHERE d.status = 'done'`, so permanently failed documents trigger clean abstention rather than serving partial or stale chunks.

---

## Evaluation & Test Results

- **Automated Test Suite (`py -m pytest -v`):** **15 passed** across corpus validation, SQLite invariants, worker 60/40 stop-resume (sequential and shuffled), bounded retries, permanent failure recording, citation checks, failed-doc abstention, and full 20-query eval checks.
- **20-Query Evaluation (`py scripts/eval_rag.py`, 100 docs / 270 chunks / 0 duplicates):**

| Eval Slice | Queries (`n`) | Recall@3 | MRR | Citation Accuracy | Abstention / Refusal |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `exact_lookup` | 5 | 1.00 | 1.00 | 1.00 | False Refusal: 0.00 |
| `semantic` | 5 | 1.00 | 1.00 | 1.00 | False Refusal: 0.00 |
| `unsupported_in_domain` | 5 | — | — | — | Abstention: 1.00 |
| `unsupported_out_of_domain` | 5 | — | — | — | Abstention: 1.00 |

---

## Limitations

1. **Local Hashed Embeddings Instead of Neural Encoders:** Vectors use deterministic 384-dim signed feature hashing with light stemming rather than neural embeddings (`sentence-transformers` or hosted embedding APIs). Synonym paraphrasing that shares no lexical stems or character 3-grams would not match as strongly as dense transformer embeddings.
2. **Extractive Answer Synthesis:** `GroundedRAG` selects and formats top-ranked source sentences directly rather than prompting an autoregressive LLM, which prevents generative hallucination at the cost of less conversational phrasing.
3. **Exact In-Memory Scan:** `HybridRetriever` computes dot products over an in-memory NumPy matrix (`O(N)` per query), which is sub-millisecond for ~270 chunks but unsuitable for multi-million-chunk corpora.
4. **Single-Writer SQLite Ceiling:** SQLite WAL handles single-worker ingestion and concurrent reads cleanly for 100–5,000 docs, but horizontal multi-worker throughput requires row-level queue locking.
5. **Corpus Scope:** Designed around synthetic structured university syllabi and memos; unseen noisy PDFs would add OCR/table-extraction failure modes before chunking.

---

## Scaling from 100 to 10,000+ Documents

At ~3 chunks per document, 10,000 documents produce ~30,000 chunks. Moving from single-machine SQLite to production scale requires targeted swaps behind the existing interfaces:

1. **Distributed Queue & Multi-Worker State (Replace SQLite):**
   - Migrate `PipelineDB` to **PostgreSQL** (`documents`, `chunks`, `ingestion_runs`) using `SELECT ... FOR UPDATE SKIP LOCKED` so N stateless workers claim batches concurrently without duplicate processing.
   - Move retry/dead-letter orchestration to a durable queue (SQS / Celery / Temporal) with visibility timeouts and dead-letter queues replacing in-process `time.sleep` backoff.
2. **Batch Embedding APIs & Cost Control:**
   - Because initial 10,000-doc ingestion and periodic re-indexing are offline workloads, submit chunk embedding requests through provider **Batch APIs** (~50% lower cost than synchronous online endpoints) while keeping the SHA-256 content-hash cache to skip unchanged chunks across runs.
3. **Approximate Nearest Neighbor (ANN) + Inverted Search:**
   - Replace full NumPy matrix scans with **HNSW / IVF** indexes (`pgvector` HNSW, Qdrant, or FAISS) paired with PostgreSQL `tsvector`/GIN or OpenSearch for BM25, tuning `ef_search` / `nprobe` for the target recall-vs-latency SLA.
4. **Decoupled Indexing & Caching:**
   - Separate ingestion workers from stateless query replicas, add Redis exact + semantic query caching, and log structured retrieval/abstention traces per `run_id` and `chunk_id` to detect silent threshold drift.

---

## AI Coding Assistant Disclosure

An AI coding assistant (Google Antigravity) was used to accelerate project scaffolding, synthetic data/eval generation, module refactoring, and automated test authoring. Every module, state transition, retrieval heuristic, and test case was reviewed and verified locally via `pytest`, `validate_data.py`, `eval_rag.py`, and `run_demo.py`.
