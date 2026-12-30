from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RetrievalMethod = Literal["bm25", "vector", "hybrid", "hybrid_rerank"]


class CitationAttempt(BaseModel):
    """One bracketed reference in the original completion, including invalid ones."""

    tag: str
    status: Literal["valid", "unknown", "ambiguous", "malformed"]
    chunk_id: str | None = None


class CitationAudit(BaseModel):
    attempts: list[CitationAttempt] = Field(default_factory=list)
    inferred_chunk_ids: list[str] = Field(default_factory=list)
    appended_chunk_id: str | None = None


class Citation(BaseModel):
    """Verifiable source citation attached to a grounded answer."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    score: float = Field(ge=0.0)
    excerpt: str


class EvidenceChunk(BaseModel):
    """Ranked evidence chunk with transparent per-stage retrieval scores."""

    rank: int = Field(ge=1)
    chunk_id: str
    doc_id: str
    title: str
    section: str
    content: str
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    final_score: float = 0.0
    support_score: float = 0.0


class TokenUsage(BaseModel):
    """Prompt and completion token accounting."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class RAGQueryRequest(BaseModel):
    """Input payload for POST /api/query."""

    question: str = Field(min_length=3, max_length=1500)
    retrieval_method: RetrievalMethod = "hybrid_rerank"
    top_k: int = Field(default=3, ge=1, le=10)


class RAGQueryResponse(BaseModel):
    """Strict output contract for every RAG query."""

    question: str
    answer: str
    grounded: bool
    refused: bool
    refusal_reason: str | None = None
    citation_audit: CitationAudit | None = None
    citations: list[Citation] = Field(default_factory=list)
    evidence: list[EvidenceChunk] = Field(default_factory=list)
    retrieval_method: RetrievalMethod
    llm_provider: str
    embedding_provider: str
    latency_ms: float = Field(ge=0.0)
    tokens: TokenUsage
    estimated_cost_usd: float = Field(ge=0.0)


class DocumentRecord(BaseModel):
    """Indexed document metadata."""

    doc_id: str
    title: str
    source_path: str
    content_hash: str
    chunk_count: int = Field(ge=0)
    created_at: str


class DocumentUploadResponse(BaseModel):
    """Result returned by POST /api/documents."""

    doc_id: str
    title: str
    content_hash: str
    chunk_count: int
    deduplicated: bool
    message: str


class DocumentDeleteResponse(BaseModel):
    """Result returned by DELETE /api/documents/{doc_id}."""

    doc_id: str
    deleted: bool
    message: str


class CitationMetrics(BaseModel):
    answered: int
    with_attempts: int
    attempts: int
    valid_attempts: int
    with_append: int
    with_inference: int
    raw_presence: float | None
    raw_validity: float | None
    automatic_rate: float | None
    claim_support: float | None = None


class EvalMethodMetrics(BaseModel):
    """Aggregated offline benchmark metrics for one retrieval method."""

    method: RetrievalMethod
    answerable_count: int
    unanswerable_count: int
    recall_at_3: float = Field(ge=0.0, le=1.0)
    mrr_at_3: float = Field(ge=0.0, le=1.0)
    citation_metrics: CitationMetrics | None = None
    citation_grounding_rate: float = Field(ge=0.0, le=1.0)
    unanswerable_refusal_rate: float = Field(ge=0.0, le=1.0)
    false_refusal_rate: float = Field(ge=0.0, le=1.0)
    p50_latency_ms: float = Field(ge=0.0)
    p95_latency_ms: float = Field(ge=0.0)
    projected_cost_100_claude_sonnet_usd: float = Field(ge=0.0)
    projected_cost_100_gpt4o_mini_usd: float = Field(ge=0.0)


class EvalQuestionResult(BaseModel):
    """Per-question diagnostic trace for auditability."""

    id: str
    question: str
    answerable: bool
    expected_doc_id: str | None = None
    expected_section: str | None = None
    retrieved_sections: list[str] = Field(default_factory=list)
    citation_audit: CitationAudit | None = None
    hit_at_3: bool | None = None
    reciprocal_rank: float | None = None
    grounded: bool
    refused: bool
    latency_ms: float


class EvalReportResponse(BaseModel):
    """Full 4-method evaluation report exposed via API and JSON artifact."""

    report_version: int = 1
    generated_at: str
    dataset_path: str
    total_questions: int
    llm_provider: str
    embedding_provider: str
    storage_backend: str
    methods: list[EvalMethodMetrics]
    details: dict[str, list[EvalQuestionResult]] = Field(default_factory=dict)
