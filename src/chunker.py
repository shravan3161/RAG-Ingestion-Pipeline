"""Contextual overlapping word-based chunker for university catalog documents."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    """Represents a single overlapping chunk with document-level context."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    context_header: str
    text: str


def build_context_header(doc_id: str, title: str, raw_text: str) -> str:
    """Build a concise document-level header prepended to every chunk (Contextual Retrieval)."""
    category = ""
    for line in raw_text.splitlines()[:6]:
        if line.startswith("Category:"):
            category = line.split(":", 1)[1].strip()
            break
    if category:
        return f"[{doc_id} | {category} | {title}]"
    return f"[{doc_id} | {title}]"


def chunk_document(
    doc_id: str,
    title: str,
    text: str,
    chunk_size: int = 95,
    overlap: int = 20,
) -> list[TextChunk]:
    """Split document text into overlapping word windows with contextual headers.

    With 134-206 word synthetic documents, chunk_size=95 and overlap=20 yield
    2-3 overlapping chunks per document so chunking and deduplication are exercised.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    words = text.split()
    header = build_context_header(doc_id, title, text)

    if not words:
        return []

    chunks: list[TextChunk] = []
    step = chunk_size - overlap
    start = 0
    chunk_index = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_text = " ".join(words[start:end])
        chunks.append(
            TextChunk(
                chunk_id=f"{doc_id}:{chunk_index}",
                doc_id=doc_id,
                chunk_index=chunk_index,
                context_header=header,
                text=chunk_text,
            )
        )
        if end == len(words):
            break
        start += step
        chunk_index += 1

    return chunks
