"""Grounded RAG answer builder with strict source citations and abstention guardrails."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.retriever import HybridRetriever, RetrievedChunk, tokenize

EXPLICIT_ID_RE = re.compile(r"\b([A-Za-z]{2,5})-?(\d{2,4})\b")

STOPWORDS = frozenset(
    {
        "a",
        "according",
        "after",
        "all",
        "allowed",
        "an",
        "and",
        "any",
        "apply",
        "are",
        "as",
        "at",
        "be",
        "because",
        "before",
        "between",
        "but",
        "by",
        "can",
        "could",
        "course",
        "do",
        "does",
        "did",
        "during",
        "each",
        "for",
        "from",
        "get",
        "given",
        "happens",
        "has",
        "have",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "listed",
        "long",
        "many",
        "maximum",
        "may",
        "minimum",
        "much",
        "must",
        "my",
        "not",
        "of",
        "on",
        "or",
        "per",
        "policy",
        "required",
        "rule",
        "rules",
        "should",
        "so",
        "than",
        "that",
        "the",
        "their",
        "there",
        "these",
        "this",
        "those",
        "through",
        "to",
        "under",
        "use",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
    }
)


@dataclass(frozen=True)
class Citation:
    """Traceable source reference pointing to a persisted SQLite chunk."""

    doc_id: str
    chunk_id: str
    title: str
    rrf_score: float
    bm25_score: float
    vector_score: float
    excerpt: str


@dataclass(frozen=True)
class RAGResponse:
    """Structured RAG response carrying either cited evidence or an explicit abstention."""

    query: str
    answer: str
    abstained: bool
    abstention_reason: str | None
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]


def extract_explicit_ids(query: str) -> list[str]:
    """Extract course codes or policy/form IDs such as CS-301, cs201, POL-03, BIO-499."""
    return [f"{prefix.upper()}-{num}" for prefix, num in EXPLICIT_ID_RE.findall(query)]


def extract_content_terms(query: str) -> list[str]:
    """Keep normalized domain-bearing tokens while ignoring generic question framing."""
    raw_terms = [tok for tok in tokenize(query) if tok not in STOPWORDS and len(tok) >= 2]
    # Preserve normalized stems even if STOPWORDS matched raw surface form.
    return [tok for tok in raw_terms if tok not in STOPWORDS]


def _split_evidence_statements(chunk: RetrievedChunk) -> list[str]:
    """Split a chunk into readable header lines and sentences without cutting mid-sentence."""
    statements: list[str] = []
    # Rejoin wrapped lines from word chunking, preserving sentence punctuation cleanly.
    normalized = " ".join(chunk.text.split())
    # Split on sentence end while avoiding breaks on academic titles like Dr. or Prof.
    parts = re.split(r"(?<!\bProf)(?<!\bDr)(?<=[.!?])\s+(?=[A-Z0-9])", normalized)
    for part in parts:
        cleaned = part.strip()
        if len(cleaned) >= 20:
            statements.append(cleaned)
    if not statements and normalized:
        statements.append(normalized)
    return statements


class GroundedRAG:
    """Executes hybrid retrieval, verifies grounding thresholds, and cites chunk IDs."""

    def __init__(
        self,
        retriever: HybridRetriever,
        top_k: int = 5,
        min_bm25_score: float = 1.5,
        min_vector_score: float = 0.22,
        min_content_coverage: float = 0.45,
        max_cited_chunks: int = 2,
    ) -> None:
        self.retriever = retriever
        self.top_k = top_k
        self.min_bm25_score = min_bm25_score
        self.min_vector_score = min_vector_score
        self.min_content_coverage = min_content_coverage
        self.max_cited_chunks = max_cited_chunks

    def _abstain(
        self,
        query: str,
        reason: str,
        retrieved: list[RetrievedChunk],
    ) -> RAGResponse:
        return RAGResponse(
            query=query,
            answer=f"Insufficient evidence in indexed documents to answer this question. ({reason})",
            abstained=True,
            abstention_reason=reason,
            citations=[],
            retrieved_chunks=retrieved,
        )

    def _check_grounding(
        self,
        query: str,
        retrieved: list[RetrievedChunk],
    ) -> tuple[bool, str | None, list[RetrievedChunk]]:
        """Decide whether retrieved evidence supports an answer or requires abstention."""
        if not retrieved:
            return False, "No indexed documents matched the query.", []

        explicit_ids = extract_explicit_ids(query)
        if explicit_ids:
            # Every explicit ID asked about must appear in retrieved evidence.
            missing_ids: list[str] = []
            matched_chunks: list[RetrievedChunk] = []
            for eid in explicit_ids:
                eid_lower = eid.lower()
                hits = [
                    c
                    for c in retrieved
                    if eid_lower in f"{c.context_header} {c.text}".lower()
                ]
                if not hits:
                    missing_ids.append(eid)
                else:
                    for h in hits:
                        if h not in matched_chunks:
                            matched_chunks.append(h)

            if missing_ids:
                return (
                    False,
                    f"Referenced identifier(s) {', '.join(missing_ids)} not found in indexed corpus.",
                    [],
                )
            # Reorder so chunks carrying the exact requested ID come first.
            supporting = matched_chunks
        else:
            supporting = retrieved

        top = supporting[0]
        if top.bm25_score < self.min_bm25_score and top.vector_score < self.min_vector_score:
            return (
                False,
                (
                    f"Retrieval confidence below threshold "
                    f"(bm25={top.bm25_score:.2f}, vector={top.vector_score:.2f})."
                ),
                [],
            )

        content_terms = set(extract_content_terms(query))
        if content_terms:
            best_coverage = 0.0
            for chunk in supporting[:3]:
                chunk_tokens = set(tokenize(f"{chunk.context_header} {chunk.text}"))
                cov = sum(1 for t in content_terms if t in chunk_tokens) / len(content_terms)
                if cov > best_coverage:
                    best_coverage = cov

            if best_coverage < self.min_content_coverage:
                return (
                    False,
                    f"Topic coverage too low ({best_coverage:.2f} < {self.min_content_coverage:.2f}).",
                    [],
                )

        if not explicit_ids and top.vector_score < self.min_vector_score:
            return (
                False,
                f"Dense semantic similarity below threshold ({top.vector_score:.2f} < {self.min_vector_score:.2f}).",
                [],
            )

        return True, None, supporting

    def answer(self, query: str) -> RAGResponse:
        """Retrieve relevant chunks, abstain if unsupported, or synthesize cited answer."""
        if self.retriever.chunk_count == 0:
            return self._abstain(query, "Index is empty; no completed documents available.", [])

        retrieved = self.retriever.search(query, top_k=self.top_k)
        ok, reason, supporting = self._check_grounding(query, retrieved)
        if not ok:
            return self._abstain(query, reason or "Insufficient evidence.", retrieved)

        content_terms = set(extract_content_terms(query))
        explicit_ids = {eid.lower() for eid in extract_explicit_ids(query)}

        # Consider top supporting chunks (at least 3) so all sections of a matched doc are eligible.
        selected_chunks = supporting[: max(self.max_cited_chunks, 3)]
        non_id_terms = content_terms - explicit_ids
        ranked_statements: list[tuple[float, str, RetrievedChunk]] = []

        for chunk in selected_chunks:
            for stmt in _split_evidence_statements(chunk):
                stmt_tokens = set(tokenize(stmt))
                topic_overlap = sum(1 for t in non_id_terms if t in stmt_tokens)
                id_overlap = sum(1 for eid in explicit_ids if eid in stmt.lower())
                score = (topic_overlap * 2.0) + (id_overlap * 0.5) + (chunk.rrf_score * 10.0)
                ranked_statements.append((score, stmt, chunk))

        ranked_statements.sort(key=lambda item: item[0], reverse=True)

        chosen_lines: list[str] = []
        seen_texts: set[str] = set()
        cited_chunks: dict[str, RetrievedChunk] = {}

        for _, stmt, chunk in ranked_statements:
            if stmt in seen_texts:
                continue
            seen_texts.add(stmt)
            chosen_lines.append(f"{stmt} [{chunk.chunk_id}]")
            cited_chunks[chunk.chunk_id] = chunk
            if len(chosen_lines) >= 2:
                break

        if not chosen_lines:
            first = selected_chunks[0]
            chosen_lines.append(f"{first.text} [{first.chunk_id}]")
            cited_chunks[first.chunk_id] = first

        citations = [
            Citation(
                doc_id=chunk.doc_id,
                chunk_id=chunk.chunk_id,
                title=chunk.title,
                rrf_score=chunk.rrf_score,
                bm25_score=chunk.bm25_score,
                vector_score=chunk.vector_score,
                excerpt=chunk.text[:180].strip(),
            )
            for chunk in cited_chunks.values()
        ]

        return RAGResponse(
            query=query,
            answer=" ".join(chosen_lines),
            abstained=False,
            abstention_reason=None,
            citations=citations,
            retrieved_chunks=retrieved,
        )
