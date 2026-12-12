"""End-to-end demonstration of 60/40 stop-resume, retries, citations, and abstention."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.generate_docs import generate_corpus  # noqa: E402
from src.db import PipelineDB  # noqa: E402
from src.embeddings import EmbeddingGateway, FaultPolicy  # noqa: E402
from src.rag import GroundedRAG  # noqa: E402
from src.retriever import HybridRetriever  # noqa: E402
from src.worker import IngestionWorker  # noqa: E402


def run_demo(db_path: Path, corpus_dir: Path, eval_path: Path) -> None:
    """Execute the full demonstration sequence step by step."""
    if not (corpus_dir / "manifest.json").is_file():
        print(f"[Setup] Generating 100 synthetic documents into {corpus_dir}...")
        generate_corpus(corpus_dir, eval_path, seed=42)

    db = PipelineDB(db_path)

    # Inject realistic gateway faults:
    # - DOC-010 fails twice transiently (HTTP 429) then recovers on attempt 3
    # - DOC-020 fails permanently (HTTP 400) without blocking the remaining docs
    faults = FaultPolicy(
        transient_failures={"DOC-010": 2},
        permanent_fail_docs={"DOC-020"},
    )
    gateway = EmbeddingGateway(fault_policy=faults)
    worker = IngestionWorker(db=db, gateway=gateway, max_retries=3, base_backoff_seconds=0.01)

    print("\n=== Step 1: Ingest 60 Documents and Deliberately Stop ===")
    run1 = worker.run(corpus_dir, stop_after=60)
    print(
        f"Run 1 status={run1['run_status']} | processed={run1['processed_this_run']} | "
        f"transient_retries={run1['transient_retries']}"
    )
    print("SQLite state after stop:", run1["db_counts"])

    print("\n=== Step 2: Restart Worker to Finish Only Remaining 40 Docs ===")
    run2 = worker.run(corpus_dir, stop_after=None)
    print(
        f"Run 2 status={run2['run_status']} | processed={run2['processed_this_run']} | "
        f"registration={run2['registration']}"
    )
    print("SQLite state after resume:", run2["db_counts"])

    print("\n=== Step 3: Verify Idempotent Re-Run Does Zero Duplicate Work ===")
    run3 = worker.run(corpus_dir)
    print(
        f"Run 3 processed={run3['processed_this_run']} | "
        f"duplicate_chunk_pairs={run3['db_counts']['duplicate_chunk_pairs']}"
    )

    print("\n=== Step 4: Inspect Transient Recovery & Permanent Failure in SQLite ===")
    recovered = db.get_document("DOC-010")
    print(f"Recovered doc: {recovered.doc_id} status={recovered.status} attempts={recovered.attempts}")
    for failed in db.get_failed_documents():
        print(f"Permanent failure: {failed.doc_id} status={failed.status} attempts={failed.attempts} error={failed.last_error}")

    print("\n=== Step 5: Query RAG — Grounded Citations & Abstention ===")
    rag = GroundedRAG(HybridRetriever(db))

    queries = [
        ("Exact Course Lookup", "What are the prerequisites, credits, and pass threshold for CS-301 Operating Systems?"),
        ("Semantic Policy Query", "What minimum GPA is required to graduate Summa Cum Laude and is rounding allowed?"),
        ("Unsupported In-Domain Trap", "What are the prerequisites and lab room for BIO-499 Synthetic Virology?"),
        ("Unsupported Out-of-Domain Query", "Which country won the 2022 FIFA World Cup final?"),
        ("Query Against Permanently Failed Doc (DOC-020 / STAT-301)", "What topics are covered in STAT-301 Stochastic Processes?"),
    ]

    for label, question in queries:
        resp = rag.answer(question)
        print(f"\n[{label}] Q: {question}")
        print(f"Abstained: {resp.abstained}")
        print(f"Answer: {resp.answer}")
        if resp.citations:
            cites = ", ".join(f"{c.chunk_id} ({c.title})" for c in resp.citations)
            print(f"Citations: {cites}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run interactive end-to-end pipeline demo.")
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Optional SQLite DB path (uses a clean temporary DB if omitted)",
    )
    parser.add_argument("--corpus-dir", type=Path, default=PROJECT_ROOT / "data" / "corpus")
    parser.add_argument("--eval-path", type=Path, default=PROJECT_ROOT / "data" / "eval_set.jsonl")
    args = parser.parse_args()

    if args.db_path is not None:
        run_demo(args.db_path, args.corpus_dir, args.eval_path)
    else:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_demo(Path(tmp_dir) / "demo.db", args.corpus_dir, args.eval_path)


if __name__ == "__main__":
    main()
