"""Tests validating the 100 synthetic documents and 20-question eval set."""

from __future__ import annotations

import json
from pathlib import Path

from data.generate_docs import EVAL_QUESTIONS, generate_corpus


def test_generates_100_unique_deterministic_documents(tmp_path: Path) -> None:
    """Corpus generation produces 100 deterministic, unique documents and matching manifest."""
    corpus_a = tmp_path / "corpus_a"
    eval_a = tmp_path / "eval_a.jsonl"
    corpus_b = tmp_path / "corpus_b"
    eval_b = tmp_path / "eval_b.jsonl"

    docs_a = generate_corpus(corpus_a, eval_a, seed=42)
    docs_b = generate_corpus(corpus_b, eval_b, seed=42)

    assert len(docs_a) == 100
    assert docs_a == docs_b

    course_docs = [d for d in docs_a if d["doc_type"] == "course_syllabus"]
    policy_docs = [d for d in docs_a if d["doc_type"] == "academic_policy"]
    assert len(course_docs) == 70
    assert len(policy_docs) == 30

    doc_ids = [d["doc_id"] for d in docs_a]
    contents = [d["content"] for d in docs_a]
    assert len(set(doc_ids)) == 100
    assert len(set(contents)) == 100

    manifest = json.loads((corpus_a / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) == 100
    for item in manifest:
        file_path = corpus_a / item["file_name"]
        assert file_path.is_file()
        word_count = len(file_path.read_text(encoding="utf-8").split())
        assert 100 <= word_count <= 250


def test_eval_set_slices_and_ground_truth_alignment(tmp_path: Path) -> None:
    """Answerable queries align with expected doc IDs and keywords; unsupported queries never leak."""
    corpus_dir = tmp_path / "corpus"
    eval_path = tmp_path / "eval_set.jsonl"
    docs = generate_corpus(corpus_dir, eval_path, seed=42)
    doc_map = {d["doc_id"]: d["content"] for d in docs}

    rows = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == len(EVAL_QUESTIONS) == 20

    slice_counts: dict[str, int] = {}
    for row in rows:
        slice_counts[row["slice"]] = slice_counts.get(row["slice"], 0) + 1
    assert slice_counts == {
        "exact_lookup": 5,
        "semantic": 5,
        "unsupported_in_domain": 5,
        "unsupported_out_of_domain": 5,
    }

    for row in rows:
        if row["expected_answerable"]:
            assert row["expected_doc_ids"], f"{row['id']} must specify expected_doc_ids"
            for doc_id in row["expected_doc_ids"]:
                text_lower = doc_map[doc_id].lower()
                for kw in row["expected_keywords"]:
                    assert kw.lower() in text_lower, f"Missing '{kw}' in {doc_id} for {row['id']}"
        else:
            assert row["expected_doc_ids"] == []

    all_corpus_lower = "\n".join(doc_map.values()).lower()
    unsupported_traps = [
        "BIO-499",
        "POL-99",
        "ARCH-210",
        "CHEM-315",
        "TOEFL",
        "shuttle bus",
        "dining meal plan",
        "FIFA",
        "parking hourly",
        "home router",
    ]
    for trap in unsupported_traps:
        assert trap.lower() not in all_corpus_lower, f"Trap '{trap}' leaked into synthetic corpus"
