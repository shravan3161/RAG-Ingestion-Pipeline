"""Hybrid BM25 + dense vector retriever fused via Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from src.db import PipelineDB
from src.embeddings import EmbeddingGateway, bytes_to_vector, tokenize_normalized


def tokenize(text: str) -> list[str]:
    """Tokenize text using shared normalized stemmer preserving IDs and decimals."""
    return tokenize_normalized(text, drop_stopwords=False)


@dataclass(frozen=True)
class RetrievedChunk:
    """Scored chunk returned by hybrid retrieval."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    title: str
    context_header: str
    text: str
    bm25_score: float
    vector_score: float
    rrf_score: float


class HybridRetriever:
    """Combines BM25 sparse matching and cosine dense similarity with RRF (k=60).

    Loads chunks strictly from documents with status='done' in SQLite so failed or
    in-flight documents never enter retrieval results.
    """

    def __init__(
        self,
        db: PipelineDB,
        gateway: EmbeddingGateway | None = None,
        rrf_k: int = 60,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ) -> None:
        self.db = db
        self.gateway = gateway or EmbeddingGateway()
        self.rrf_k = rrf_k
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b

        self._rows: list[dict[str, object]] = []
        self._doc_freqs: Counter[str] = Counter()
        self._term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._avg_dl: float = 0.0
        self._matrix: np.ndarray | None = None
        self.refresh()

    @property
    def chunk_count(self) -> int:
        return len(self._rows)

    def refresh(self) -> None:
        """Reload all indexed chunks from SQLite and rebuild in-memory BM25 + dense structures."""
        raw_rows = self.db.get_indexed_chunks()
        self._rows = []
        self._doc_freqs = Counter()
        self._term_freqs = []
        self._doc_lengths = []
        vectors: list[np.ndarray] = []

        for row in raw_rows:
            combined_text = f"{row['context_header']} {row['text']}"
            tokens = tokenize(combined_text)
            tf = Counter(tokens)
            self._rows.append(dict(row))
            self._term_freqs.append(tf)
            self._doc_lengths.append(len(tokens))
            for term in tf:
                self._doc_freqs[term] += 1
            vectors.append(bytes_to_vector(row["embedding_blob"]))

        n_docs = len(self._rows)
        self._avg_dl = (sum(self._doc_lengths) / n_docs) if n_docs > 0 else 0.0
        self._matrix = np.vstack(vectors) if vectors else None

    def _compute_bm25_scores(self, query_tokens: list[str]) -> list[float]:
        n_docs = len(self._rows)
        if n_docs == 0 or not query_tokens:
            return [0.0] * n_docs

        scores = [0.0] * n_docs
        unique_q = set(query_tokens)
        avg_dl = max(self._avg_dl, 1.0)

        for term in unique_q:
            df = self._doc_freqs.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for idx, tf_map in enumerate(self._term_freqs):
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                dl = self._doc_lengths[idx]
                denom = tf + self.bm25_k1 * (1.0 - self.bm25_b + self.bm25_b * (dl / avg_dl))
                scores[idx] += idf * (tf * (self.bm25_k1 + 1.0)) / denom

        return scores

    def _compute_vector_scores(self, query: str) -> list[float]:
        if self._matrix is None or len(self._rows) == 0:
            return []
        q_vec = self.gateway.embed_query(query)
        sims = self._matrix @ q_vec
        return [float(x) for x in sims]

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Search indexed chunks using BM25 + dense vector similarity fused via RRF."""
        if not self._rows or top_k <= 0:
            return []

        query_tokens = tokenize(query)
        bm25_scores = self._compute_bm25_scores(query_tokens)
        vec_scores = self._compute_vector_scores(query)

        # Rank only chunks with positive signal so unmatched queries do not earn artificial RRF score.
        bm25_ranked = [
            idx
            for idx, score in sorted(enumerate(bm25_scores), key=lambda x: x[1], reverse=True)
            if score > 0.0
        ]
        vec_ranked = [
            idx
            for idx, score in sorted(enumerate(vec_scores), key=lambda x: x[1], reverse=True)
            if score > 0.0
        ]

        bm25_rank_map = {idx: rank + 1 for rank, idx in enumerate(bm25_ranked)}
        vec_rank_map = {idx: rank + 1 for rank, idx in enumerate(vec_ranked)}

        candidate_indices = set(bm25_ranked) | set(vec_ranked)
        fused: list[tuple[int, float]] = []
        for idx in candidate_indices:
            rrf = 0.0
            if idx in bm25_rank_map:
                rrf += 1.0 / (self.rrf_k + bm25_rank_map[idx])
            if idx in vec_rank_map:
                rrf += 1.0 / (self.rrf_k + vec_rank_map[idx])
            fused.append((idx, rrf))

        fused.sort(key=lambda item: (item[1], bm25_scores[item[0]], vec_scores[item[0]]), reverse=True)

        results: list[RetrievedChunk] = []
        for idx, rrf_score in fused[:top_k]:
            row = self._rows[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=str(row["chunk_id"]),
                    doc_id=str(row["doc_id"]),
                    chunk_index=int(row["chunk_index"]),
                    title=str(row["title"]),
                    context_header=str(row["context_header"]),
                    text=str(row["text"]),
                    bm25_score=bm25_scores[idx],
                    vector_score=vec_scores[idx],
                    rrf_score=rrf_score,
                )
            )
        return results
