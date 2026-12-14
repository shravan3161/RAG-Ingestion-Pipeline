"""Resumable document ingestion worker with bounded transient retries and crash recovery."""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chunker import chunk_document  # noqa: E402
from src.db import ChunkInput, DocumentRecord, PipelineDB  # noqa: E402
from src.embeddings import (  # noqa: E402
    EmbeddingGateway,
    FaultPolicy,
    PermanentAPIError,
    TransientAPIError,
    vector_to_bytes,
)


def load_corpus_documents(corpus_dir: Path) -> list[tuple[str, str, str, str]]:
    """Read manifest.json and return (doc_id, title, source_path, content) tuples."""
    manifest_path = corpus_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    docs: list[tuple[str, str, str, str]] = []
    for item in manifest:
        file_path = corpus_dir / item["file_name"]
        content = file_path.read_text(encoding="utf-8")
        docs.append((item["doc_id"], item["title"], str(file_path), content))
    return docs


class IngestionWorker:
    """Processes unfinished documents in SQLite with bounded retries and safe stop/resume."""

    def __init__(
        self,
        db: PipelineDB,
        gateway: EmbeddingGateway | None = None,
        chunk_size: int = 95,
        overlap: int = 20,
        max_retries: int = 3,
        base_backoff_seconds: float = 0.05,
        max_backoff_seconds: float = 1.0,
    ) -> None:
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1")
        self.db = db
        self.gateway = gateway or EmbeddingGateway()
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.max_retries = max_retries
        self.base_backoff_seconds = base_backoff_seconds
        self.max_backoff_seconds = max_backoff_seconds

    def _process_single(self, doc: DocumentRecord) -> tuple[bool, int]:
        """Chunk, embed with bounded retries, and persist a single document.

        Returns (succeeded, transient_retries_performed).
        """
        content = Path(doc.source_path).read_text(encoding="utf-8")
        chunks = chunk_document(
            doc_id=doc.doc_id,
            title=doc.title,
            text=content,
            chunk_size=self.chunk_size,
            overlap=self.overlap,
        )
        embed_inputs = [f"{c.context_header}\n{c.text}" for c in chunks]

        self.db.mark_processing(doc.doc_id)
        attempts = doc.attempts
        transient_retries = 0

        if attempts >= self.max_retries:
            self.db.record_failure(
                doc.doc_id,
                attempts=attempts,
                error_message="Retry budget already exhausted prior to restart",
                permanent=True,
            )
            return False, 0

        while attempts < self.max_retries:
            attempts += 1
            try:
                vectors = self.gateway.embed_chunks(doc.doc_id, embed_inputs)
                chunk_rows = [
                    ChunkInput(
                        chunk_id=chunk.chunk_id,
                        doc_id=chunk.doc_id,
                        chunk_index=chunk.chunk_index,
                        text=chunk.text,
                        context_header=chunk.context_header,
                        embedding_bytes=vector_to_bytes(vec),
                    )
                    for chunk, vec in zip(chunks, vectors)
                ]
                self.db.save_chunks_and_mark_done(doc.doc_id, attempts=attempts, chunks=chunk_rows)
                return True, transient_retries

            except PermanentAPIError as exc:
                self.db.record_failure(
                    doc.doc_id,
                    attempts=attempts,
                    error_message=str(exc),
                    permanent=True,
                )
                return False, transient_retries

            except TransientAPIError as exc:
                exhausted = attempts >= self.max_retries
                error_msg = (
                    f"Retries exhausted ({attempts}/{self.max_retries}): {exc}" if exhausted else str(exc)
                )
                self.db.record_failure(
                    doc.doc_id,
                    attempts=attempts,
                    error_message=error_msg,
                    permanent=exhausted,
                )
                if exhausted:
                    return False, transient_retries

                transient_retries += 1
                backoff = min(self.max_backoff_seconds, self.base_backoff_seconds * (2 ** (attempts - 1)))
                if backoff > 0:
                    time.sleep(backoff)

        return False, transient_retries

    def run(
        self,
        corpus_dir: Path,
        stop_after: int | None = None,
        shuffle: bool = True,
        seed: int | None = None,
        stop_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Register docs idempotently, recover crashed rows, and ingest pending docs."""
        if stop_after is not None and stop_after < 0:
            raise ValueError("stop_after must be non-negative")

        docs = load_corpus_documents(corpus_dir)
        reg_summary = self.db.register_documents(docs)
        recovered_processing = self.db.reset_interrupted_processing()

        run_id = self.db.start_run(stop_after=stop_after)
        pending = self.db.get_pending_documents()
        if shuffle:
            if seed is not None:
                random.Random(seed).shuffle(pending)
            else:
                random.shuffle(pending)

        batch = pending if stop_after is None else pending[:stop_after]
        processed_this_run = 0
        succeeded_this_run = 0
        failed_this_run = 0
        total_retries = 0
        stopped_by_user = False

        for doc in batch:
            if stop_event is not None and stop_event.is_set():
                stopped_by_user = True
                break
            ok, retries = self._process_single(doc)
            processed_this_run += 1
            total_retries += retries
            if ok:
                succeeded_this_run += 1
            else:
                failed_this_run += 1

        db_counts = self.db.get_status_counts()
        run_status = (
            "stopped_early"
            if (stopped_by_user or (stop_after is not None and db_counts["pending"] > 0 and processed_this_run == stop_after))
            else "completed"
        )
        self.db.finish_run(
            run_id=run_id,
            processed_docs=processed_this_run,
            failed_docs=failed_this_run,
            status=run_status,
        )

        return {
            "run_id": run_id,
            "run_status": run_status,
            "registration": reg_summary,
            "recovered_processing": recovered_processing,
            "processed_this_run": processed_this_run,
            "succeeded_this_run": succeeded_this_run,
            "failed_this_run": failed_this_run,
            "transient_retries": total_retries,
            "db_counts": db_counts,
        }


def _parse_transient_spec(specs: list[str]) -> dict[str, int]:
    """Parse DOC-XXX=N specifications into a {doc_id: failure_count} map."""
    parsed: dict[str, int] = {}
    for spec in specs:
        if "=" in spec:
            doc_id, count_str = spec.split("=", 1)
            parsed[doc_id.strip()] = int(count_str)
        else:
            parsed[spec.strip()] = 1
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run resumable document ingestion into SQLite.")
    parser.add_argument("--corpus-dir", type=Path, default=PROJECT_ROOT / "data" / "corpus")
    parser.add_argument("--db-path", type=Path, default=PROJECT_ROOT / "data" / "pipeline.db")
    parser.add_argument("--stop-after", type=int, default=None, help="Stop after handling N documents")
    parser.add_argument("--no-shuffle", action="store_true", help="Disable random document order")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--backoff", type=float, default=0.05)
    parser.add_argument(
        "--transient-doc",
        action="append",
        default=[],
        help="Simulate transient failures before recovery, e.g. DOC-010=2",
    )
    parser.add_argument(
        "--always-transient-doc",
        action="append",
        default=[],
        help="Simulate continuous transient errors to test retry exhaustion, e.g. DOC-015",
    )
    parser.add_argument(
        "--permanent-fail-doc",
        action="append",
        default=[],
        help="Simulate immediate permanent failure, e.g. DOC-020",
    )
    args = parser.parse_args()

    fault_policy = FaultPolicy(
        transient_failures=_parse_transient_spec(args.transient_doc),
        always_transient_docs=set(args.always_transient_doc),
        permanent_fail_docs=set(args.permanent_fail_doc),
    )
    db = PipelineDB(args.db_path)
    gateway = EmbeddingGateway(fault_policy=fault_policy)
    worker = IngestionWorker(
        db=db,
        gateway=gateway,
        max_retries=args.max_retries,
        base_backoff_seconds=args.backoff,
    )
    summary = worker.run(
        corpus_dir=args.corpus_dir,
        stop_after=args.stop_after,
        shuffle=not args.no_shuffle,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
