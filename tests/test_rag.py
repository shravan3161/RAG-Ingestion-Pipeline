"""Tests for hybrid BM25 + vector retrieval, grounded citations, and strict abstention."""

from __future__ import annotations

import json
from pathlib import Path

from data.generate_docs import generate_corpus
from src.db import PipelineDB
from src.embeddings import EmbeddingGateway, FaultPolicy
from src.rag import GroundedRAG
from src.retriever import HybridRetriever
from src.worker import IngestionWorker


def _ingest_all(tmp_path: Path, fault_policy: FaultPolicy | None = None) -> tuple[PipelineDB, Path]:
    corpus_dir = tmp_path / "corpus"
    eval_path = tmp_path / "eval_set.jsonl"
    generate_corpus(corpus_dir, eval_path, seed=42)
    db = PipelineDB(tmp_path / "pipeline.db")
    gateway = EmbeddingGateway(fault_policy=fault_policy)
    worker = IngestionWorker(db=db, gateway=gateway, base_backoff_seconds=0.0)
    worker.run(corpus_dir)
    return db, eval_path


def test_rag_cites_sources_and_abstains_on_traps(tmp_path: Path) -> None:
    """Answerable questions return exact doc citations; unsupported traps abstain."""
    db, _ = _ingest_all(tmp_path)
    rag = GroundedRAG(HybridRetriever(db))

    exact = rag.answer("What are the prerequisites, credits, and pass threshold for CS-301 Operating Systems?")
    assert not exact.abstained
    assert any(c.doc_id == "DOC-006" for c in exact.citations)
    assert "[DOC-006:" in exact.answer

    semantic = rag.answer("What minimum GPA is required to graduate Summa Cum Laude and is rounding allowed?")
    assert not semantic.abstained
    assert any(c.doc_id == "DOC-094" for c in semantic.citations)
    assert "[DOC-094:" in semantic.answer

    in_domain_trap = rag.answer("What are the prerequisites and lab room for BIO-499 Synthetic Virology?")
    assert in_domain_trap.abstained
    assert in_domain_trap.citations == []

    out_of_domain_trap = rag.answer("Which country won the 2022 FIFA World Cup final?")
    assert out_of_domain_trap.abstained
    assert out_of_domain_trap.citations == []


def test_rag_abstains_when_source_doc_permanently_failed_ingestion(tmp_path: Path) -> None:
    """If a document failed ingestion, queries targeting it must abstain instead of leaking."""
    db, _ = _ingest_all(tmp_path, fault_policy=FaultPolicy(permanent_fail_docs={"DOC-073"}))
    rag = GroundedRAG(HybridRetriever(db))

    # DOC-073 is POL-03; since ingestion failed permanently, RAG must abstain cleanly.
    res = rag.answer("Under POL-03, what is the late submission penalty per 24 hours?")
    assert res.abstained
    assert res.citations == []

    # Unaffected policy POL-01 (DOC-071) still answers accurately with citation.
    ok_res = rag.answer("What form is required under POL-01 for a missed final examination?")
    assert not ok_res.abstained
    assert any(c.doc_id == "DOC-071" for c in ok_res.citations)


def test_eval_set_end_to_end_recall_and_abstention(tmp_path: Path) -> None:
    """All 20 evaluation queries achieve strong retrieval recall and strict abstention."""
    db, eval_path = _ingest_all(tmp_path)
    rag = GroundedRAG(HybridRetriever(db))
    rows = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    for row in rows:
        resp = rag.answer(row["question"])
        if row["expected_answerable"]:
            assert not resp.abstained, f"False refusal on {row['id']}: {resp.abstention_reason}"
            cited_docs = {c.doc_id for c in resp.citations}
            assert any(did in cited_docs for did in row["expected_doc_ids"]), (
                f"{row['id']} expected {row['expected_doc_ids']}, got citations {cited_docs}"
            )
            top3_docs = [c.doc_id for c in resp.retrieved_chunks[:3]]
            assert any(did in top3_docs for did in row["expected_doc_ids"]), (
                f"{row['id']} missing from top-3 retrieved: {top3_docs}"
            )
        else:
            assert resp.abstained, f"Expected abstention on {row['id']} ({row['slice']}), got: {resp.answer}"
            assert resp.citations == []
