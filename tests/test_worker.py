"""Tests for overlapping contextual chunking, fault gateway, and resumable 60/40 worker."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from data.generate_docs import generate_corpus
from src.chunker import chunk_document
from src.db import PipelineDB
from src.embeddings import EmbeddingGateway, FaultPolicy, bytes_to_vector
from src.worker import IngestionWorker


def _prepare_corpus(tmp_path: Path) -> Path:
    corpus_dir = tmp_path / "corpus"
    generate_corpus(corpus_dir, tmp_path / "eval_set.jsonl", seed=42)
    return corpus_dir


def test_chunker_creates_overlapping_chunks_with_context_header(tmp_path: Path) -> None:
    """Generated documents split into multiple overlapping chunks with doc-level context."""
    corpus_dir = _prepare_corpus(tmp_path)
    doc_text = (corpus_dir / "DOC-006.txt").read_text(encoding="utf-8")

    chunks = chunk_document("DOC-006", "CS-301: Operating Systems", doc_text, chunk_size=95, overlap=20)
    assert len(chunks) >= 2
    assert chunks[0].chunk_id == "DOC-006:0"
    assert chunks[1].chunk_id == "DOC-006:1"
    assert "[DOC-006 | Course Syllabus | CS-301: Operating Systems]" == chunks[0].context_header

    first_tail = chunks[0].text.split()[-20:]
    second_head = chunks[1].text.split()[:20]
    assert first_tail == second_head


def test_embedding_gateway_cache_and_vector_roundtrip() -> None:
    """Embeddings serialize to float32 bytes cleanly and identical text hits gateway cache."""
    gateway = EmbeddingGateway()
    vecs_first = gateway.embed_chunks("DOC-001", ["CS-301 Operating Systems", "CS-301 Operating Systems"])
    assert len(vecs_first) == 2
    assert vecs_first[0].shape == (384,)
    assert np.isclose(np.linalg.norm(vecs_first[0]), 1.0, atol=1e-5)
    assert gateway.cache_hits == 1

    raw = vecs_first[0].tobytes()
    restored = bytes_to_vector(raw)
    assert np.allclose(vecs_first[0], restored)


def test_worker_stop_after_60_and_resume_40_without_duplicates(tmp_path: Path) -> None:
    """Stopping at 60 and restarting processes only the remaining 40 with zero duplicate chunks."""
    corpus_dir = _prepare_corpus(tmp_path)
    db = PipelineDB(tmp_path / "pipeline.db")
    worker = IngestionWorker(db=db, base_backoff_seconds=0.0)

    # Run 1: deliberately stop after 60 documents.
    run1 = worker.run(corpus_dir, stop_after=60)
    assert run1["run_status"] == "stopped_early"
    assert run1["processed_this_run"] == 60
    assert run1["succeeded_this_run"] == 60
    assert run1["failed_this_run"] == 0
    assert run1["db_counts"]["done"] == 60
    assert run1["db_counts"]["pending"] == 40
    assert run1["db_counts"]["duplicate_chunk_pairs"] == 0
    chunks_at_60 = run1["db_counts"]["total_chunks"]
    assert chunks_at_60 >= 120

    # Run 2: restart without stop_after -> processes ONLY the remaining 40 docs.
    run2 = worker.run(corpus_dir, stop_after=None)
    assert run2["run_status"] == "completed"
    assert run2["processed_this_run"] == 40
    assert run2["succeeded_this_run"] == 40
    assert run2["failed_this_run"] == 0
    assert run2["db_counts"]["done"] == 100
    assert run2["db_counts"]["pending"] == 0
    assert run2["db_counts"]["failed"] == 0
    assert run2["db_counts"]["duplicate_chunk_pairs"] == 0
    chunks_at_100 = run2["db_counts"]["total_chunks"]
    assert chunks_at_100 > chunks_at_60

    # Run 3: re-running again is completely idempotent (0 work, same chunk count).
    run3 = worker.run(corpus_dir)
    assert run3["processed_this_run"] == 0
    assert run3["db_counts"]["total_chunks"] == chunks_at_100
    assert run3["db_counts"]["duplicate_chunk_pairs"] == 0


def test_worker_stop_and_resume_shuffled_order_zero_duplicates(tmp_path: Path) -> None:
    """Shuffling document order on stop and resume still completes all 100 cleanly."""
    corpus_dir = _prepare_corpus(tmp_path)
    db = PipelineDB(tmp_path / "pipeline.db")
    worker = IngestionWorker(db=db, base_backoff_seconds=0.0)

    run1 = worker.run(corpus_dir, stop_after=60, shuffle=True, seed=7)
    assert run1["processed_this_run"] == 60
    assert run1["db_counts"]["pending"] == 40

    run2 = worker.run(corpus_dir, shuffle=True, seed=99)
    assert run2["processed_this_run"] == 40
    assert run2["db_counts"]["done"] == 100
    assert run2["db_counts"]["pending"] == 0
    assert run2["db_counts"]["duplicate_chunk_pairs"] == 0


def test_worker_bounded_transient_retry_and_permanent_failure(tmp_path: Path) -> None:
    """Transient errors recover within max_retries; permanent and exhausted errors record failed."""
    corpus_dir = _prepare_corpus(tmp_path)
    db = PipelineDB(tmp_path / "pipeline.db")
    fault_policy = FaultPolicy(
        transient_failures={"DOC-010": 2},
        always_transient_docs={"DOC-015"},
        permanent_fail_docs={"DOC-020"},
    )
    worker = IngestionWorker(
        db=db,
        gateway=EmbeddingGateway(fault_policy=fault_policy),
        max_retries=3,
        base_backoff_seconds=0.0,
    )

    summary = worker.run(corpus_dir)
    assert summary["processed_this_run"] == 100
    assert summary["succeeded_this_run"] == 98
    assert summary["failed_this_run"] == 2
    assert summary["transient_retries"] == 4  # 2 retries for DOC-010 + 2 retries before DOC-015 exhausted
    assert summary["db_counts"]["done"] == 98
    assert summary["db_counts"]["failed"] == 2
    assert summary["db_counts"]["pending"] == 0
    assert summary["db_counts"]["duplicate_chunk_pairs"] == 0

    # DOC-010 succeeded after 2 transient errors -> 3 total attempts, no error recorded.
    doc_010 = db.get_document("DOC-010")
    assert doc_010 is not None
    assert doc_010.status == "done"
    assert doc_010.attempts == 3
    assert doc_010.last_error is None

    # DOC-015 exhausted bounded retries (3 attempts); DOC-020 failed permanently on attempt 1.
    failed = {d.doc_id: d for d in db.get_failed_documents()}
    assert set(failed.keys()) == {"DOC-015", "DOC-020"}
    assert failed["DOC-015"].attempts == 3
    assert "Retries exhausted" in (failed["DOC-015"].last_error or "")
    assert failed["DOC-020"].attempts == 1
    assert "Permanent" in (failed["DOC-020"].last_error or "")

    # Failed documents must not expose any chunks to RAG retrieval.
    indexed_doc_ids = {row["doc_id"] for row in db.get_indexed_chunks()}
    assert "DOC-015" not in indexed_doc_ids
    assert "DOC-020" not in indexed_doc_ids
    assert len(indexed_doc_ids) == 98

    # Restarting does not endlessly retry permanently failed documents.
    rerun = worker.run(corpus_dir)
    assert rerun["processed_this_run"] == 0
