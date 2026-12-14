"""Atomic SQLite state persistence for resumable RAG document ingestion."""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def sha256_text(text: str) -> str:
    """Compute a stable SHA-256 hex digest for document content."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DocumentRecord:
    """Represents a document row stored in SQLite."""

    doc_id: str
    title: str
    source_path: str
    content_hash: str
    status: str
    attempts: int
    last_error: str | None
    updated_at: str


@dataclass(frozen=True)
class ChunkInput:
    """Chunk payload ready to be persisted alongside its embedding vector."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    text: str
    context_header: str
    embedding_bytes: bytes


class PipelineDB:
    """Manages SQLite schema, idempotent registration, and atomic worker state transitions."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id       TEXT PRIMARY KEY,
                    title        TEXT NOT NULL,
                    source_path  TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    status       TEXT NOT NULL CHECK(status IN ('pending', 'processing', 'done', 'failed')),
                    attempts     INTEGER NOT NULL DEFAULT 0,
                    last_error   TEXT,
                    updated_at   TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id       TEXT PRIMARY KEY,
                    doc_id         TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    chunk_index    INTEGER NOT NULL,
                    text           TEXT NOT NULL,
                    context_header TEXT NOT NULL,
                    embedding_blob BLOB NOT NULL,
                    UNIQUE(doc_id, chunk_index)
                );

                CREATE TABLE IF NOT EXISTS ingestion_runs (
                    run_id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    started_at      TEXT NOT NULL,
                    finished_at     TEXT,
                    stop_after      INTEGER,
                    processed_docs  INTEGER NOT NULL DEFAULT 0,
                    failed_docs     INTEGER NOT NULL DEFAULT 0,
                    status          TEXT NOT NULL DEFAULT 'running'
                );

                CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);
                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
                """
            )

    def register_documents(self, docs: Iterable[tuple[str, str, str, str]]) -> dict[str, int]:
        """Idempotently register (doc_id, title, source_path, content) tuples.

        - New docs are inserted with status='pending'.
        - Existing docs with matching content_hash keep their current status untouched.
        - Existing docs whose content_hash changed are reset to 'pending' and old chunks cleared.
        """
        now = utc_now_iso()
        inserted = 0
        unchanged = 0
        updated = 0

        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            for doc_id, title, source_path, content in docs:
                content_hash = sha256_text(content)
                existing = conn.execute(
                    "SELECT content_hash FROM documents WHERE doc_id = ?;",
                    (doc_id,),
                ).fetchone()

                if existing is None:
                    conn.execute(
                        """
                        INSERT INTO documents (doc_id, title, source_path, content_hash, status, attempts, last_error, updated_at)
                        VALUES (?, ?, ?, ?, 'pending', 0, NULL, ?);
                        """,
                        (doc_id, title, source_path, content_hash, now),
                    )
                    inserted += 1
                elif existing["content_hash"] != content_hash:
                    conn.execute("DELETE FROM chunks WHERE doc_id = ?;", (doc_id,))
                    conn.execute(
                        """
                        UPDATE documents
                        SET title = ?, source_path = ?, content_hash = ?, status = 'pending',
                            attempts = 0, last_error = NULL, updated_at = ?
                        WHERE doc_id = ?;
                        """,
                        (title, source_path, content_hash, now, doc_id),
                    )
                    updated += 1
                else:
                    unchanged += 1

        return {"inserted": inserted, "updated": updated, "unchanged": unchanged}

    def reset_interrupted_processing(self) -> int:
        """Recover any rows left in 'processing' after an unexpected crash."""
        now = utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE documents
                SET status = 'pending', updated_at = ?
                WHERE status = 'processing';
                """,
                (now,),
            )
            return cur.rowcount

    def get_pending_documents(self, limit: int | None = None) -> list[DocumentRecord]:
        """Fetch unfinished documents in deterministic doc_id order."""
        sql = """
            SELECT doc_id, title, source_path, content_hash, status, attempts, last_error, updated_at
            FROM documents
            WHERE status = 'pending'
            ORDER BY doc_id ASC
        """
        params: tuple[object, ...] = ()
        if limit is not None:
            sql += " LIMIT ?"
            params = (limit,)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [DocumentRecord(**dict(row)) for row in rows]

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        """Fetch a single document record by ID."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT doc_id, title, source_path, content_hash, status, attempts, last_error, updated_at
                FROM documents
                WHERE doc_id = ?;
                """,
                (doc_id,),
            ).fetchone()
            return DocumentRecord(**dict(row)) if row else None

    def mark_processing(self, doc_id: str) -> None:
        """Transition a pending document into active processing state."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE documents
                SET status = 'processing', updated_at = ?
                WHERE doc_id = ?;
                """,
                (utc_now_iso(), doc_id),
            )

    def record_failure(self, doc_id: str, attempts: int, error_message: str, permanent: bool) -> None:
        """Record a transient or permanent processing failure for a document."""
        next_status = "failed" if permanent else "pending"
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE documents
                SET status = ?, attempts = ?, last_error = ?, updated_at = ?
                WHERE doc_id = ?;
                """,
                (next_status, attempts, error_message, utc_now_iso(), doc_id),
            )

    def save_chunks_and_mark_done(
        self,
        doc_id: str,
        attempts: int,
        chunks: list[ChunkInput],
    ) -> None:
        """Atomically persist all chunks for a document and mark it 'done'.

        Deletes any stale partial chunks for doc_id inside the same transaction so
        restarts never create duplicate chunk rows.
        """
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute("DELETE FROM chunks WHERE doc_id = ?;", (doc_id,))
            conn.executemany(
                """
                INSERT INTO chunks (chunk_id, doc_id, chunk_index, text, context_header, embedding_blob)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                [
                    (
                        c.chunk_id,
                        c.doc_id,
                        c.chunk_index,
                        c.text,
                        c.context_header,
                        c.embedding_bytes,
                    )
                    for c in chunks
                ],
            )
            conn.execute(
                """
                UPDATE documents
                SET status = 'done', attempts = ?, last_error = NULL, updated_at = ?
                WHERE doc_id = ?;
                """,
                (attempts, now, doc_id),
            )

    def start_run(self, stop_after: int | None) -> int:
        """Log the start of an ingestion worker execution."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO ingestion_runs (started_at, stop_after, status)
                VALUES (?, ?, 'running');
                """,
                (utc_now_iso(), stop_after),
            )
            return int(cur.lastrowid)

    def finish_run(self, run_id: int, processed_docs: int, failed_docs: int, status: str) -> None:
        """Finalize an ingestion run audit entry."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE ingestion_runs
                SET finished_at = ?, processed_docs = ?, failed_docs = ?, status = ?
                WHERE run_id = ?;
                """,
                (utc_now_iso(), processed_docs, failed_docs, status, run_id),
            )

    def get_status_counts(self) -> dict[str, int]:
        """Return document status breakdown, total chunks, and duplicate check count."""
        with self._connect() as conn:
            counts = {"pending": 0, "processing": 0, "done": 0, "failed": 0}
            for row in conn.execute("SELECT status, COUNT(*) AS cnt FROM documents GROUP BY status;"):
                counts[row["status"]] = int(row["cnt"])

            total_docs = sum(counts.values())
            total_chunks = int(conn.execute("SELECT COUNT(*) FROM chunks;").fetchone()[0])
            dup_groups = int(
                conn.execute(
                    """
                    SELECT COUNT(*) FROM (
                        SELECT doc_id, chunk_index, COUNT(*) AS c
                        FROM chunks
                        GROUP BY doc_id, chunk_index
                        HAVING c > 1
                    );
                    """
                ).fetchone()[0]
            )
            return {
                **counts,
                "total_docs": total_docs,
                "total_chunks": total_chunks,
                "duplicate_chunk_pairs": dup_groups,
            }

    def get_failed_documents(self) -> list[DocumentRecord]:
        """Return all permanently failed documents."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT doc_id, title, source_path, content_hash, status, attempts, last_error, updated_at
                FROM documents
                WHERE status = 'failed'
                ORDER BY doc_id ASC;
                """
            ).fetchall()
            return [DocumentRecord(**dict(row)) for row in rows]

    def get_indexed_chunks(self) -> list[sqlite3.Row]:
        """Load chunks belonging strictly to successfully completed ('done') documents."""
        with self._connect() as conn:
            return conn.execute(
                """
                SELECT c.chunk_id, c.doc_id, c.chunk_index, c.text, c.context_header, c.embedding_blob, d.title
                FROM chunks AS c
                JOIN documents AS d ON d.doc_id = c.doc_id
                WHERE d.status = 'done'
                ORDER BY c.doc_id ASC, c.chunk_index ASC;
                """
            ).fetchall()

    def list_documents(self) -> list[DocumentRecord]:
        """Return all registered documents ordered by doc_id."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT doc_id, title, source_path, content_hash, status, attempts, last_error, updated_at
                FROM documents
                ORDER BY doc_id ASC;
                """
            ).fetchall()
            return [DocumentRecord(**dict(row)) for row in rows]
