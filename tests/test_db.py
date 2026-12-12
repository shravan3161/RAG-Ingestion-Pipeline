"""Unit and invariant tests for atomic SQLite persistence in src/db.py."""

from __future__ import annotations

import random
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from data.generate_docs import generate_corpus
from src.db import ChunkInput, PipelineDB


def _fake_embedding_bytes(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=16).astype(np.float32)
    return vec.tobytes()


def _load_corpus_tuples(tmp_path: Path) -> list[tuple[str, str, str, str]]:
    corpus_dir = tmp_path / "corpus"
    eval_path = tmp_path / "eval_set.jsonl"
    docs = generate_corpus(corpus_dir, eval_path, seed=42)
    return [
        (d["doc_id"], d["title"], str(corpus_dir / f"{d['doc_id']}.txt"), d["content"])
        for d in docs
    ]


def test_idempotent_registration_and_hash_invalidation(tmp_path: Path) -> None:
    """Re-registering unchanged docs is a no-op; modified content resets chunks and status."""
    db = PipelineDB(tmp_path / "pipeline.db")
    docs = _load_corpus_tuples(tmp_path)

    first = db.register_documents(docs)
    assert first == {"inserted": 100, "updated": 0, "unchanged": 0}

    # Mark DOC-001 as done with a chunk.
    db.save_chunks_and_mark_done(
        "DOC-001",
        attempts=1,
        chunks=[ChunkInput("DOC-001:0", "DOC-001", 0, "chunk zero", "hdr", _fake_embedding_bytes(1))],
    )

    second = db.register_documents(docs)
    assert second == {"inserted": 0, "updated": 0, "unchanged": 100}
    assert db.get_document("DOC-001").status == "done"

    # Mutate DOC-001 content -> old chunks should clear and status should reset to pending.
    modified_docs = list(docs)
    did, title, path, content = modified_docs[0]
    modified_docs[0] = (did, title, path, content + "\nAmended syllabus note.")
    third = db.register_documents(modified_docs)
    assert third == {"inserted": 0, "updated": 1, "unchanged": 99}

    doc_after = db.get_document("DOC-001")
    assert doc_after is not None and doc_after.status == "pending"
    assert db.get_status_counts()["total_chunks"] == 0


def test_partial_60_resume_remaining_40_even_in_random_order(tmp_path: Path) -> None:
    """Stopping after 60 docs and shuffling input leaves exact 40 pending with zero duplicates."""
    db = PipelineDB(tmp_path / "pipeline.db")
    docs = _load_corpus_tuples(tmp_path)
    db.register_documents(docs)

    # Simulate completing 60 documents (2 chunks each = 120 chunks).
    for idx, (doc_id, title, _, _) in enumerate(docs[:60]):
        chunks = [
            ChunkInput(f"{doc_id}:0", doc_id, 0, f"text 0 {doc_id}", title, _fake_embedding_bytes(idx * 2)),
            ChunkInput(f"{doc_id}:1", doc_id, 1, f"text 1 {doc_id}", title, _fake_embedding_bytes(idx * 2 + 1)),
        ]
        db.save_chunks_and_mark_done(doc_id, attempts=1, chunks=chunks)

    # Shuffle registration order on restart -> must keep 60 done and 40 pending.
    shuffled = list(docs)
    random.Random(99).shuffle(shuffled)
    reg_after = db.register_documents(shuffled)
    assert reg_after == {"inserted": 0, "updated": 0, "unchanged": 100}

    pending = db.get_pending_documents()
    assert len(pending) == 40
    assert [d.doc_id for d in pending] == [f"DOC-{i:03d}" for i in range(61, 101)]

    # Saving the same doc twice replaces atomically rather than duplicating chunks.
    db.save_chunks_and_mark_done(
        "DOC-001",
        attempts=2,
        chunks=[
            ChunkInput("DOC-001:0", "DOC-001", 0, "updated 0", "h", _fake_embedding_bytes(10)),
            ChunkInput("DOC-001:1", "DOC-001", 1, "updated 1", "h", _fake_embedding_bytes(11)),
        ],
    )
    counts = db.get_status_counts()
    assert counts["done"] == 60
    assert counts["pending"] == 40
    assert counts["total_chunks"] == 120
    assert counts["duplicate_chunk_pairs"] == 0


def test_unique_constraint_prevents_duplicate_doc_chunk_pair(tmp_path: Path) -> None:
    """SQLite UNIQUE(doc_id, chunk_index) rejects duplicate chunk rows directly."""
    db = PipelineDB(tmp_path / "pipeline.db")
    db.register_documents([("DOC-001", "Title", "DOC-001.txt", "hello world")])

    with db._connect() as conn:
        conn.execute(
            "INSERT INTO chunks (chunk_id, doc_id, chunk_index, text, context_header, embedding_blob) "
            "VALUES ('c1', 'DOC-001', 0, 'a', 'h', ?);",
            (_fake_embedding_bytes(1),),
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO chunks (chunk_id, doc_id, chunk_index, text, context_header, embedding_blob) "
                "VALUES ('c2', 'DOC-001', 0, 'b', 'h', ?);",
                (_fake_embedding_bytes(2),),
            )


def test_crash_recovery_and_failure_isolation(tmp_path: Path) -> None:
    """Interrupted 'processing' resets to 'pending'; failed docs stay excluded from indexed chunks."""
    db = PipelineDB(tmp_path / "pipeline.db")
    db.register_documents(
        [
            ("DOC-001", "Done Doc", "1.txt", "alpha"),
            ("DOC-002", "Crashed Doc", "2.txt", "beta"),
            ("DOC-003", "Transient Fail Doc", "3.txt", "gamma"),
            ("DOC-004", "Permanent Fail Doc", "4.txt", "delta"),
        ]
    )

    db.save_chunks_and_mark_done(
        "DOC-001",
        attempts=1,
        chunks=[ChunkInput("DOC-001:0", "DOC-001", 0, "alpha chunk", "Done Doc", _fake_embedding_bytes(1))],
    )
    db.mark_processing("DOC-002")
    db.record_failure("DOC-003", attempts=1, error_message="HTTP 429 rate limit", permanent=False)
    db.record_failure("DOC-004", attempts=3, error_message="HTTP 400 malformed input", permanent=True)

    # Simulate pre-existing stale chunk under DOC-004 to verify get_indexed_chunks filters on status='done'.
    with db._connect() as conn:
        conn.execute(
            "INSERT INTO chunks (chunk_id, doc_id, chunk_index, text, context_header, embedding_blob) "
            "VALUES ('DOC-004:0', 'DOC-004', 0, 'leaked text', 'Permanent Fail Doc', ?);",
            (_fake_embedding_bytes(4),),
        )

    recovered = db.reset_interrupted_processing()
    assert recovered == 1
    assert db.get_document("DOC-002").status == "pending"
    assert db.get_document("DOC-003").status == "pending"
    assert db.get_document("DOC-003").attempts == 1
    assert db.get_document("DOC-004").status == "failed"

    failed = db.get_failed_documents()
    assert [f.doc_id for f in failed] == ["DOC-004"]
    assert failed[0].last_error == "HTTP 400 malformed input"

    indexed = db.get_indexed_chunks()
    assert [row["doc_id"] for row in indexed] == ["DOC-001"]


def test_ingestion_runs_audit_logging(tmp_path: Path) -> None:
    """Worker run history records start, stop_after, counts, and completion status."""
    db = PipelineDB(tmp_path / "pipeline.db")
    run_id = db.start_run(stop_after=60)
    db.finish_run(run_id, processed_docs=60, failed_docs=0, status="stopped_early")

    with db._connect() as conn:
        row = conn.execute("SELECT * FROM ingestion_runs WHERE run_id = ?;", (run_id,)).fetchone()
        assert row is not None
        assert row["stop_after"] == 60
        assert row["processed_docs"] == 60
        assert row["failed_docs"] == 0
        assert row["status"] == "stopped_early"
        assert row["finished_at"] is not None
