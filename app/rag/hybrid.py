from __future__ import annotations

import math
import re
from dataclasses import dataclass

from app.rag.bm25 import BM25Retriever, tokenize
from app.rag.embeddings import Embedder, LocalSemanticEmbedder
from app.schemas import EvidenceChunk, RetrievalMethod
from app.storage.vector_store import StoredChunk, VectorStore

_GENERIC_LOW_SIGNAL_TERMS: frozenset[str] = frozenset(
    {
        "annual",
        "monthly",
        "maximum",
        "minimum",
        "rate",
        "rates",
        "percent",
        "percentage",
        "fee",
        "long",
        "many",
        "much",
        "fast",
        "soon",
        "days",
        "day",
        "hour",
        "hours",
        "year",
        "years",
        "time",
        "policy",
        "rule",
        "rules",
        "standard",
        "required",
        "require",
        "report",
        "data",
        "company",
        "organization",
        "employee",
        "client",
        "customer",
        "service",
        "system",
        "access",
        "security",
        "period",
        "window",
        "level",
        "trigger",
    }
)


@dataclass
class CandidateScores:
    """Intermediate retrieval feature vector for one candidate chunk."""

    chunk: StoredChunk
    bm25_score: float = 0.0
    bm25_rank: int | None = None
    vector_score: float = 0.0
    vector_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    support_score: float = 0.0
    final_score: float = 0.0


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    if len(tokens) < 2:
        return set()
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def _extract_heading_line(chunk: StoredChunk) -> str:
    """Return the section code and full section heading sentence without splitting on 'Sec.' or decimals."""
    protected = re.sub(r"\b(Sec|No|Art)\.", r"\1<DOT>", chunk.content)
    first_sentence = re.split(r"(?<=[.!?])\s+", protected.strip(), maxsplit=1)[0]
    first_sentence = first_sentence.replace("<DOT>", ".")
    return f"{chunk.section} {first_sentence}".lower()


def _extract_codes_and_numbers(text: str) -> set[str]:
    """Extract regulatory codes, percentages, and explicit identifiers like Sec. 27, SEV-1, 99.30%."""
    matches = re.findall(r"(?:sec\.?\s*\d+(?:\.\d+)?|sev-\d+|cc\d+\.\d+|tls\s*\d\.\d|aes-\d+(?:-gcm)?|\d+(?:\.\d+)?%?)", text.lower())
    return {re.sub(r"\s+", " ", m).strip() for m in matches}


class HybridRetriever:
    """Executes sparse BM25, dense vector, RRF hybrid, and cross-feature reranked retrieval."""

    def __init__(
        self,
        bm25: BM25Retriever,
        store: VectorStore,
        embedder: Embedder,
        rrf_k: int = 60,
    ) -> None:
        self._bm25 = bm25
        self._store = store
        self._embedder = embedder
        self._rrf_k = rrf_k

    def _compute_support_score(
        self,
        query: str,
        q_tokens: list[str],
        q_concepts: set[str],
        cand: CandidateScores,
    ) -> float:
        """Estimate calibrated evidence support in [0, 1] for the unanswerable refusal guard."""
        if not q_tokens:
            return 0.0

        chunk_text = f"{cand.chunk.section} {cand.chunk.title} {cand.chunk.content}"
        chunk_tokens = set(tokenize(chunk_text, remove_stopwords=True, stem=True))

        # Separate high-specificity query terms from generic domain-agnostic words.
        q_unique = list(dict.fromkeys(q_tokens))
        specific_q = [t for t in q_unique if t not in _GENERIC_LOW_SIGNAL_TERMS]
        eval_terms = specific_q if specific_q else q_unique

        matched_specific = [t for t in eval_terms if t in chunk_tokens]
        lexical_coverage = len(matched_specific) / max(len(eval_terms), 1)

        # Out-of-vocabulary penalty: trap questions introduce specific terms absent from the entire corpus.
        in_corpus_specific = [t for t in eval_terms if self._bm25.idf(t) > 0.0]
        corpus_vocab_ratio = len(in_corpus_specific) / max(len(eval_terms), 1)

        # Concept overlap for semantic paraphrases (when local semantic embedder is active)
        concept_overlap = 0.0
        if q_concepts and isinstance(self._embedder, LocalSemanticEmbedder):
            chunk_concepts = self._embedder.extract_concepts(chunk_text)
            shared = q_concepts & chunk_concepts
            concept_overlap = len(shared) / max(len(q_concepts), 1)
            # Require at least 2 shared concepts or 1 shared concept + lexical match to trust paraphrase
            if len(shared) == 1 and lexical_coverage < 0.15:
                concept_overlap *= 0.45

        bm25_norm = 1.0 - math.exp(-max(cand.bm25_score, 0.0) / 8.0)
        vec_score = max(0.0, min(1.0, cand.vector_score))

        # Blend lexical specificity, BM25 strength, semantic cosine, and concept agreement.
        raw_support = (
            0.34 * lexical_coverage
            + 0.24 * vec_score
            + 0.24 * concept_overlap
            + 0.18 * bm25_norm
        )

        # Dampen support sharply when almost none of the query's specific terms exist in the corpus
        # AND semantic alignment is weak (strong hallmark of an out-of-scope trap question).
        if corpus_vocab_ratio < 0.25 and concept_overlap < 0.50:
            raw_support *= 0.45
        elif lexical_coverage == 0.0 and concept_overlap < 0.50:
            raw_support *= 0.50

        return round(max(0.0, min(1.0, raw_support)), 4)

    def _compute_rerank_score(
        self,
        query: str,
        query_embedding: list[float],
        q_tokens: list[str],
        q_bigrams: set[tuple[str, str]],
        q_codes: set[str],
        q_concepts: set[str],
        cand: CandidateScores,
        max_rrf: float,
        max_bm25: float,
    ) -> float:
        """Cross-feature reranker scoring heading match (lexical + semantic), phrases, codes, and hybrid synergy."""
        heading_text = _extract_heading_line(cand.chunk)
        full_text = f"{cand.chunk.section} {cand.chunk.title} {cand.chunk.content}".lower()

        heading_tokens = set(tokenize(heading_text, remove_stopwords=True, stem=True))
        body_tokens = tokenize(full_text, remove_stopwords=True, stem=True)
        body_token_set = set(body_tokens)
        body_bigrams = _bigrams(body_tokens)

        q_unique = list(dict.fromkeys(q_tokens))
        q_len = max(len(q_unique), 1)

        # 1. Normalized RRF, BM25, and dense cosine priors
        rrf_norm = (cand.rrf_score / max_rrf) if max_rrf > 0.0 else 0.0
        bm25_norm = (cand.bm25_score / max_bm25) if max_bm25 > 0.0 else 0.0
        vec_score = max(0.0, min(1.0, cand.vector_score))

        # 2. Section / heading lexical & semantic alignment (key disambiguator across sibling sections)
        heading_hits = sum(1 for t in q_unique if t in heading_tokens)
        heading_lex_ratio = heading_hits / q_len
        heading_emb = self._embedder.embed_query(heading_text)
        heading_sem_sim = max(
            0.0,
            min(1.0, sum(a * b for a, b in zip(query_embedding, heading_emb, strict=True))),
        )
        heading_score = max(heading_lex_ratio, heading_sem_sim)

        # 3. Exact phrase & bigram overlap
        bigram_hits = len(q_bigrams & body_bigrams)
        bigram_ratio = bigram_hits / max(len(q_bigrams), 1) if q_bigrams else 0.0

        raw_q_words = [w for w in re.findall(r"[a-z0-9\-]+", query.lower()) if len(w) >= 3]
        phrase_bonus = 0.0
        for idx in range(len(raw_q_words) - 1):
            phrase = f"{raw_q_words[idx]} {raw_q_words[idx + 1]}"
            if phrase in full_text:
                phrase_bonus = min(1.0, phrase_bonus + 0.35)

        # 4. Specific code / section number / tier alignment (e.g., Sec. 27, SEV-1, TLS 1.3)
        code_bonus = 0.0
        if q_codes:
            chunk_codes = _extract_codes_and_numbers(full_text)
            exact_code_hits = len(q_codes & chunk_codes)
            if exact_code_hits > 0:
                code_bonus = min(1.0, exact_code_hits / len(q_codes))

        # 5. Semantic concept coverage + F1 (scoped to section + body to avoid doc-title bleed)
        concept_score = 0.0
        if q_concepts and isinstance(self._embedder, LocalSemanticEmbedder):
            section_scoped_text = f"{cand.chunk.section} {cand.chunk.content}".lower()
            chunk_concepts = self._embedder.extract_concepts(section_scoped_text)
            shared = q_concepts & chunk_concepts
            if shared:
                recall_c = len(shared) / len(q_concepts)
                prec_c = len(shared) / max(len(chunk_concepts), 1)
                f1_c = (2.0 * recall_c * prec_c) / max(recall_c + prec_c, 1e-6)
                concept_score = 0.65 * recall_c + 0.35 * f1_c

        # 6. IDF-weighted lexical overlap in body
        idf_total = sum(max(self._bm25.idf(t), 0.1) for t in q_unique)
        idf_hit = sum(max(self._bm25.idf(t), 0.1) for t in q_unique if t in body_token_set)
        idf_coverage = idf_hit / max(idf_total, 1e-6)

        rerank = (
            0.30 * vec_score
            + 0.24 * concept_score
            + 0.16 * heading_score
            + 0.08 * idf_coverage
            + 0.08 * bm25_norm
            + 0.06 * max(bigram_ratio, phrase_bonus)
            + 0.04 * code_bonus
            + 0.04 * rrf_norm
        )
        return round(max(0.0, min(1.0, rerank)), 4)

    def retrieve(
        self,
        query: str,
        method: RetrievalMethod = "hybrid_rerank",
        top_k: int = 3,
        candidate_pool: int = 10,
    ) -> list[EvidenceChunk]:
        """Run the requested retrieval strategy and return ranked EvidenceChunk items."""
        pool_size = max(candidate_pool, top_k * 3)
        fusion_cutoff = max(top_k * 2, 6)
        bm25_results = self._bm25.search(query, top_k=pool_size)
        query_embedding = self._embedder.embed_query(query)
        vector_results = self._store.vector_search(query_embedding, top_k=pool_size)

        candidates: dict[str, CandidateScores] = {}

        top_bm25 = bm25_results[0][1] if bm25_results else 0.0
        bm25_floor = top_bm25 * 0.20

        for rank_idx, (chunk, score) in enumerate(bm25_results, start=1):
            cand = candidates.setdefault(chunk.chunk_id, CandidateScores(chunk=chunk))
            cand.bm25_score = round(float(score), 4)
            if rank_idx <= fusion_cutoff and score > 0.0 and score >= bm25_floor:
                cand.bm25_rank = rank_idx

        top_vec = vector_results[0][1] if vector_results else 0.0
        vec_floor = top_vec * 0.45

        for rank_idx, (chunk, score) in enumerate(vector_results, start=1):
            cand = candidates.setdefault(chunk.chunk_id, CandidateScores(chunk=chunk))
            cand.vector_score = round(float(score), 4)
            if rank_idx <= fusion_cutoff and score > 0.0 and score >= vec_floor:
                cand.vector_rank = rank_idx

        if not candidates:
            return []

        # Reciprocal Rank Fusion (RRF, k=60) over high-confidence sparse + dense ranks
        for cand in candidates.values():
            rrf = 0.0
            if cand.bm25_rank is not None:
                rrf += 1.0 / (self._rrf_k + cand.bm25_rank)
            if cand.vector_rank is not None:
                rrf += 1.0 / (self._rrf_k + cand.vector_rank)
            cand.rrf_score = round(rrf, 6)

        q_tokens = tokenize(query, remove_stopwords=True, stem=True)
        q_bigrams = _bigrams(q_tokens)
        q_codes = _extract_codes_and_numbers(query)
        q_concepts = (
            self._embedder.extract_concepts(query)
            if isinstance(self._embedder, LocalSemanticEmbedder)
            else set()
        )

        max_rrf = max((c.rrf_score for c in candidates.values()), default=1.0) or 1.0
        max_bm25 = max((c.bm25_score for c in candidates.values()), default=1.0) or 1.0

        for cand in candidates.values():
            cand.support_score = self._compute_support_score(query, q_tokens, q_concepts, cand)
            cand.rerank_score = self._compute_rerank_score(
                query=query,
                query_embedding=query_embedding,
                q_tokens=q_tokens,
                q_bigrams=q_bigrams,
                q_codes=q_codes,
                q_concepts=q_concepts,
                cand=cand,
                max_rrf=max_rrf,
                max_bm25=max_bm25,
            )

        # Select final ranking key strictly according to the chosen retrieval method.
        all_cands = list(candidates.values())
        if method == "bm25":
            # Only keep positive BM25 matches first; tie-break deterministically by chunk_id
            all_cands.sort(key=lambda c: (c.bm25_score, -c.chunk.chunk_index), reverse=True)
            for c in all_cands:
                c.final_score = c.bm25_score
        elif method == "vector":
            all_cands.sort(key=lambda c: (c.vector_score, -c.chunk.chunk_index), reverse=True)
            for c in all_cands:
                c.final_score = c.vector_score
        elif method == "hybrid":
            all_cands.sort(key=lambda c: (c.rrf_score, c.vector_score, c.bm25_score), reverse=True)
            for c in all_cands:
                c.final_score = round(c.rrf_score, 6)
        elif method == "hybrid_rerank":
            # Rerank the top RRF pool (standard two-stage retrieve-then-rerank pattern)
            all_cands.sort(key=lambda c: (c.rrf_score, c.vector_score), reverse=True)
            rerank_pool = all_cands[: max(10, top_k * 3)]
            rerank_pool.sort(key=lambda c: (c.rerank_score, c.rrf_score), reverse=True)
            all_cands = rerank_pool
            for c in all_cands:
                c.final_score = c.rerank_score
        else:
            raise ValueError(f"Unknown retrieval method: {method}")

        evidence: list[EvidenceChunk] = []
        for rank_idx, cand in enumerate(all_cands[:top_k], start=1):
            evidence.append(
                EvidenceChunk(
                    rank=rank_idx,
                    chunk_id=cand.chunk.chunk_id,
                    doc_id=cand.chunk.doc_id,
                    title=cand.chunk.title,
                    section=cand.chunk.section,
                    content=cand.chunk.content,
                    bm25_score=cand.bm25_score,
                    vector_score=cand.vector_score,
                    rrf_score=cand.rrf_score,
                    rerank_score=cand.rerank_score,
                    final_score=cand.final_score,
                    support_score=cand.support_score,
                )
            )
        return evidence
