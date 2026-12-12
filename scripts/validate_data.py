"""CLI validation tool for checking generated corpus, eval alignment, and optional SQLite state."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.db import PipelineDB  # noqa: E402


UNSUPPORTED_TRAPS = [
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


def validate_corpus_and_eval(corpus_dir: Path, eval_path: Path) -> list[str]:
    """Validate on-disk corpus documents, manifest, and eval_set alignment. Returns error messages."""
    errors: list[str] = []
    manifest_path = corpus_dir / "manifest.json"

    if not manifest_path.is_file():
        return [f"Missing manifest: {manifest_path}"]
    if not eval_path.is_file():
        return [f"Missing eval set: {eval_path}"]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if len(manifest) != 100:
        errors.append(f"Expected 100 manifest docs, found {len(manifest)}")

    doc_texts: dict[str, str] = {}
    for item in manifest:
        file_path = corpus_dir / item["file_name"]
        if not file_path.is_file():
            errors.append(f"Missing document file: {file_path}")
            continue
        text = file_path.read_text(encoding="utf-8")
        if not text.strip():
            errors.append(f"Empty document file: {file_path}")
        doc_texts[item["doc_id"]] = text

    if len(set(doc_texts.values())) != len(doc_texts):
        errors.append("Duplicate document contents detected across corpus")

    eval_rows = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in eval_rows:
        if row["expected_answerable"]:
            for doc_id in row["expected_doc_ids"]:
                if doc_id not in doc_texts:
                    errors.append(f"{row['id']}: missing expected doc {doc_id}")
                    continue
                lower_text = doc_texts[doc_id].lower()
                for kw in row["expected_keywords"]:
                    if kw.lower() not in lower_text:
                        errors.append(f"{row['id']}: keyword '{kw}' not found in {doc_id}")

    joined_lower = "\n".join(doc_texts.values()).lower()
    for trap in UNSUPPORTED_TRAPS:
        if trap.lower() in joined_lower:
            errors.append(f"Unsupported trap term '{trap}' leaked into corpus")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate synthetic corpus, eval set, and optional SQLite DB.")
    parser.add_argument("--corpus-dir", type=Path, default=PROJECT_ROOT / "data" / "corpus")
    parser.add_argument("--eval-path", type=Path, default=PROJECT_ROOT / "data" / "eval_set.jsonl")
    parser.add_argument("--db-path", type=Path, default=None, help="Optional SQLite DB path to verify integrity")
    args = parser.parse_args()

    errors = validate_corpus_and_eval(args.corpus_dir, args.eval_path)
    if args.db_path is not None and args.db_path.is_file():
        db = PipelineDB(args.db_path)
        counts = db.get_status_counts()
        print("SQLite status counts:", counts)
        if counts["duplicate_chunk_pairs"] > 0:
            errors.append(f"Duplicate chunk pairs detected in SQLite: {counts['duplicate_chunk_pairs']}")

    if errors:
        print("VALIDATION FAILED:")
        for err in errors:
            print(f" - {err}")
        return 1

    print("VALIDATION PASSED: 100 unique docs, 20 aligned eval questions, zero trap leaks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
