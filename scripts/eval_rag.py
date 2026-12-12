"""Evaluation script reporting slice-by-slice RAG retrieval, citation, and abstention metrics."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.db import PipelineDB  # noqa: E402
from src.rag import GroundedRAG  # noqa: E402
from src.retriever import HybridRetriever  # noqa: E402
from src.worker import IngestionWorker  # noqa: E402


def evaluate_pipeline(corpus_dir: Path, eval_path: Path, db_path: Path | None = None) -> dict[str, object]:
    """Run all queries in eval_set.jsonl and aggregate metrics per slice."""
    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    if db_path is None:
        temp_dir = tempfile.TemporaryDirectory()
        effective_db = Path(temp_dir.name) / "eval.db"
    else:
        effective_db = db_path

    try:
        db = PipelineDB(effective_db)
        if db.get_status_counts()["done"] == 0:
            worker = IngestionWorker(db=db, base_backoff_seconds=0.0)
            worker.run(corpus_dir)

        rag = GroundedRAG(HybridRetriever(db))
        rows = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]

        slice_stats: dict[str, dict[str, float]] = defaultdict(
            lambda: {
                "count": 0,
                "recall_at_3_hits": 0,
                "mrr_sum": 0.0,
                "citation_hits": 0,
                "false_refusals": 0,
                "abstention_hits": 0,
            }
        )

        details: list[dict[str, object]] = []
        for row in rows:
            resp = rag.answer(row["question"])
            sl = row["slice"]
            st = slice_stats[sl]
            st["count"] += 1

            if row["expected_answerable"]:
                expected = set(row["expected_doc_ids"])
                top3_docs = [c.doc_id for c in resp.retrieved_chunks[:3]]
                if expected & set(top3_docs):
                    st["recall_at_3_hits"] += 1

                # Reciprocal rank over top_k retrieved chunks.
                rr = 0.0
                for rank, chunk in enumerate(resp.retrieved_chunks, start=1):
                    if chunk.doc_id in expected:
                        rr = 1.0 / rank
                        break
                st["mrr_sum"] += rr

                if resp.abstained:
                    st["false_refusals"] += 1
                elif expected & {c.doc_id for c in resp.citations}:
                    st["citation_hits"] += 1

                details.append(
                    {
                        "id": row["id"],
                        "slice": sl,
                        "abstained": resp.abstained,
                        "cited_docs": [c.doc_id for c in resp.citations],
                        "expected_docs": list(expected),
                        "reason": resp.abstention_reason,
                    }
                )
            else:
                if resp.abstained and not resp.citations:
                    st["abstention_hits"] += 1
                details.append(
                    {
                        "id": row["id"],
                        "slice": sl,
                        "abstained": resp.abstained,
                        "cited_docs": [c.doc_id for c in resp.citations],
                        "reason": resp.abstention_reason,
                    }
                )

        summary: dict[str, dict[str, float]] = {}
        for sl, st in slice_stats.items():
            n = st["count"]
            if sl in ("exact_lookup", "semantic"):
                summary[sl] = {
                    "n": int(n),
                    "recall_at_3": round(st["recall_at_3_hits"] / n, 3),
                    "mrr": round(st["mrr_sum"] / n, 3),
                    "citation_accuracy": round(st["citation_hits"] / n, 3),
                    "false_refusal_rate": round(st["false_refusals"] / n, 3),
                }
            else:
                summary[sl] = {
                    "n": int(n),
                    "abstention_accuracy": round(st["abstention_hits"] / n, 3),
                }

        return {"summary": summary, "details": details, "db_counts": db.get_status_counts()}
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline metrics across 20 test queries.")
    parser.add_argument("--corpus-dir", type=Path, default=PROJECT_ROOT / "data" / "corpus")
    parser.add_argument("--eval-path", type=Path, default=PROJECT_ROOT / "data" / "eval_set.jsonl")
    parser.add_argument("--db-path", type=Path, default=None)
    args = parser.parse_args()

    report = evaluate_pipeline(args.corpus_dir, args.eval_path, db_path=args.db_path)
    print(json.dumps(report["summary"], indent=2))
    print("DB counts:", report["db_counts"])


if __name__ == "__main__":
    main()
