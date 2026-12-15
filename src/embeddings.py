"""Unified embedding gateway with deterministic local vectors and simulated API faults."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

import numpy as np

EMBEDDING_DIM = 384
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
COMPACT_ID_RE = re.compile(r"^([a-z]{2,5})(\d{2,4})$")

EMBED_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "because",
        "by",
        "can",
        "do",
        "does",
        "did",
        "due",
        "for",
        "from",
        "has",
        "have",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "must",
        "my",
        "not",
        "of",
        "on",
        "or",
        "per",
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
        "to",
        "under",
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


class TransientAPIError(RuntimeError):
    """Retryable upstream API error (e.g., HTTP 429 rate limit or 503 timeout)."""


class PermanentAPIError(RuntimeError):
    """Non-retryable upstream API error (e.g., HTTP 400 malformed payload)."""


@dataclass
class FaultPolicy:
    """Configurable failure injection rules per document ID for testing retries."""

    transient_failures: dict[str, int] = field(default_factory=dict)
    always_transient_docs: set[str] = field(default_factory=set)
    permanent_fail_docs: set[str] = field(default_factory=set)


def light_stem(token: str) -> str:
    """Apply lightweight morphological normalization while leaving codes/numbers intact."""
    if "-" in token or "." in token or any(ch.isdigit() for ch in token) or len(token) <= 4:
        return token
    for suffix, repl in (
        ("ination", ""),
        ("ations", ""),
        ("ation", ""),
        ("ities", "y"),
        ("ness", ""),
        ("ings", ""),
        ("ing", ""),
        ("ies", "y"),
        ("ied", "y"),
        ("ed", ""),
        ("es", ""),
        ("ly", ""),
        ("s", ""),
    ):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            stem = token[: -len(suffix)] + repl
            # Normalize trailing doubled consonant or silent 'e' loss cleanly if long enough.
            if len(stem) >= 4 and stem[-1] == stem[-2]:
                stem = stem[:-1]
            return stem
    return token


def tokenize_normalized(text: str, drop_stopwords: bool = False) -> list[str]:
    """Tokenize text preserving hyphenated IDs/decimals and normalizing inflections."""
    raw = TOKEN_RE.findall(text.lower())
    out: list[str] = []
    for tok in raw:
        compact = COMPACT_ID_RE.match(tok)
        if compact:
            tok = f"{compact.group(1)}-{compact.group(2)}"
        if drop_stopwords and tok in EMBED_STOPWORDS:
            continue
        stem = light_stem(tok)
        if drop_stopwords and stem in EMBED_STOPWORDS:
            continue
        out.append(stem)
    return out


def _hash_feature(feature: str, dim: int = EMBEDDING_DIM) -> tuple[int, float]:
    """Map a text feature deterministically to (bucket_index, +/-1.0 sign)."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    raw = int.from_bytes(digest, "little")
    idx = raw % dim
    sign = 1.0 if ((raw >> 32) & 1) == 0 else -1.0
    return idx, sign


def embed_text_local(text: str, dim: int = EMBEDDING_DIM) -> np.ndarray:
    """Compute a deterministic L2-normalized float32 vector over filtered stems and subwords."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = tokenize_normalized(text, drop_stopwords=True)

    for tok in tokens:
        idx, sign = _hash_feature(f"w:{tok}", dim)
        vec[idx] += sign * 2.0

        if len(tok) >= 4:
            for pos in range(len(tok) - 2):
                c_idx, c_sign = _hash_feature(f"c3:{tok[pos:pos + 3]}", dim)
                vec[c_idx] += c_sign * 0.25

    for a, b in zip(tokens, tokens[1:]):
        b_idx, b_sign = _hash_feature(f"bg:{a}_{b}", dim)
        vec[b_idx] += b_sign * 1.0

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


def vector_to_bytes(vec: np.ndarray) -> bytes:
    """Serialize float32 numpy vector into raw bytes for SQLite BLOB storage."""
    return np.asarray(vec, dtype=np.float32).tobytes()


def bytes_to_vector(blob: bytes) -> np.ndarray:
    """Deserialize float32 numpy vector from SQLite BLOB bytes."""
    return np.frombuffer(blob, dtype=np.float32)


class EmbeddingGateway:
    """Model gateway enforcing exact text caching and deterministic fault simulation."""

    def __init__(self, fault_policy: FaultPolicy | None = None, dim: int = EMBEDDING_DIM) -> None:
        self.fault_policy = fault_policy or FaultPolicy()
        self.dim = dim
        self._transient_attempts_seen: dict[str, int] = {}
        self._cache: dict[str, np.ndarray] = {}
        self.cache_hits = 0
        self.api_calls = 0

    def _check_faults(self, doc_id: str) -> None:
        if doc_id in self.fault_policy.permanent_fail_docs:
            raise PermanentAPIError(f"HTTP 400 Permanent payload rejection for {doc_id}")

        if doc_id in self.fault_policy.always_transient_docs:
            raise TransientAPIError(f"HTTP 503 Upstream timeout for {doc_id}")

        target_failures = self.fault_policy.transient_failures.get(doc_id, 0)
        if target_failures > 0:
            seen = self._transient_attempts_seen.get(doc_id, 0) + 1
            self._transient_attempts_seen[doc_id] = seen
            if seen <= target_failures:
                raise TransientAPIError(
                    f"HTTP 429 Simulated rate limit for {doc_id} (transient failure {seen}/{target_failures})"
                )

    def embed_chunks(self, doc_id: str, texts: list[str]) -> list[np.ndarray]:
        """Embed all chunk texts for a document, simulating gateway faults when configured."""
        self.api_calls += 1
        self._check_faults(doc_id)
        return [self.embed_query(text, count_call=False) for text in texts]

    def embed_query(self, text: str, count_call: bool = True) -> np.ndarray:
        """Embed a single text string using exact SHA-256 response caching."""
        if count_call:
            self.api_calls += 1
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()
        cached = self._cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            return cached

        vec = embed_text_local(text, dim=self.dim)
        self._cache[key] = vec
        return vec
