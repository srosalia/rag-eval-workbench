from __future__ import annotations

import math
import re
from collections import Counter

from app.storage.vector_store import StoredChunk

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "can",
        "could",
        "do",
        "does",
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
        "of",
        "on",
        "or",
        "our",
        "should",
        "shall",
        "such",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "to",
        "under",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "would",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")


def simple_stem(token: str) -> str:
    """Lightweight deterministic suffix stripping for lexical normalization."""
    if len(token) <= 3 or any(ch.isdigit() for ch in token):
        return token
    for suffix in ("ings", "ment", "tion", "sion", "ness", "able", "ible", "ing", "ied", "ies", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "ies":
                return token[:-3] + "y"
            if suffix == "ied":
                return token[:-3] + "y"
            return token[: -len(suffix)]
    return token


def tokenize(text: str, remove_stopwords: bool = True, stem: bool = True) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms preserving codes like SEV-1 and TLS 1.3."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    result: list[str] = []
    for tok in raw_tokens:
        if remove_stopwords and tok in STOPWORDS:
            continue
        if len(tok) == 1 and not tok.isdigit():
            continue
        result.append(simple_stem(tok) if stem else tok)
    return result


class BM25Retriever:
    """In-memory Okapi BM25 retriever synchronized with stored chunks."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: list[StoredChunk] = []
        self._doc_freqs: dict[str, int] = {}
        self._term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._avg_doc_len: float = 0.0
        self._idf: dict[str, float] = {}

    def index(self, chunks: list[StoredChunk]) -> None:
        """Build or rebuild the inverted statistics for all chunks."""
        self._chunks = list(chunks)
        self._doc_freqs = {}
        self._term_freqs = []
        self._doc_lengths = []

        for chunk in self._chunks:
            # Give slight lexical weight to section identifier and content together.
            combined = f"{chunk.section} {chunk.title} {chunk.content}"
            tokens = tokenize(combined, remove_stopwords=True, stem=True)
            tf = Counter(tokens)
            self._term_freqs.append(tf)
            self._doc_lengths.append(len(tokens))
            for term in tf:
                self._doc_freqs[term] = self._doc_freqs.get(term, 0) + 1

        n_docs = len(self._chunks)
        self._avg_doc_len = (sum(self._doc_lengths) / n_docs) if n_docs else 0.0
        self._idf = {}
        for term, df in self._doc_freqs.items():
            # BM25+ smoothed positive IDF
            self._idf[term] = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def idf(self, term: str) -> float:
        """Return IDF weight for a stemmed term (0.0 if unseen)."""
        return self._idf.get(term, 0.0)

    def search(self, query: str, top_k: int = 10) -> list[tuple[StoredChunk, float]]:
        """Score all chunks against query and return top_k sorted by BM25 score."""
        if not self._chunks:
            return []

        q_tokens = tokenize(query, remove_stopwords=True, stem=True)
        if not q_tokens:
            return []

        scores: list[tuple[int, float]] = []
        avg_dl = self._avg_doc_len or 1.0

        for idx, tf in enumerate(self._term_freqs):
            dl = self._doc_lengths[idx]
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl))
                score += idf * ((freq * (self.k1 + 1.0)) / denom)
            scores.append((idx, score))

        scores.sort(key=lambda item: item[1], reverse=True)
        return [(self._chunks[idx], float(score)) for idx, score in scores[:top_k]]
