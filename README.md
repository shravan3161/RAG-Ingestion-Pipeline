# RAG Ingestion Pipeline

Resumable document ingestion and RAG pipeline for a synthetic 100-document University Course Catalog & Academic Rules corpus (`DOC-001` to `DOC-100`).

## Current Components

- `data/generate_docs.py` — Deterministically generates 100 synthetic documents (70 course syllabi across `CS`, `STAT`, `MATH`, `PHYS`, and `ECON`, plus 30 academic policy memos `POL-01` through `POL-30`) and a 20-question labeled `eval_set.jsonl`.
- `src/db.py` — Atomic SQLite state layer (`PipelineDB`) tracking document status (`pending`, `processing`, `done`, `failed`), retry attempts, errors, ingestion run history, and deduplicated chunks (`UNIQUE(doc_id, chunk_index)`).

## Setup

```bash
pip install -r requirements.txt
py data/generate_docs.py
```
