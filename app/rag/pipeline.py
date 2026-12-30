from __future__ import annotations

import time
from pathlib import Path

from app.config import Settings, get_settings
from app.ingestion.chunker import chunk_document, extract_text_from_bytes
from app.rag.bm25 import BM25Retriever
from app.rag.embeddings import Embedder, create_embedder
from app.rag.hybrid import HybridRetriever
from app.rag.synthesizer import GroundedSynthesizer
from app.schemas import (
    DocumentRecord,
    DocumentUploadResponse,
    RAGQueryResponse,
    RetrievalMethod,
)
from app.storage.vector_store import VectorStore, create_vector_store


class RAGPipeline:
    """Unified Hybrid-RAG orchestrator for ingestion, retrieval, and grounded synthesis."""

    def __init__(
        self,
        settings: Settings | None = None,
        store: VectorStore | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or create_embedder(
            provider=self.settings.effective_embedding_provider(),
            dim=self.settings.embedding_dim,
            openai_api_key=self.settings.openai_api_key,
            openai_model=self.settings.openai_embedding_model,
        )
        self.store = store or create_vector_store(
            database_url=self.settings.database_url,
            embedding_dim=self.embedder.dimension,
        )
        self.bm25 = BM25Retriever()
        self.retriever = HybridRetriever(
            bm25=self.bm25,
            store=self.store,
            embedder=self.embedder,
            rrf_k=self.settings.rrf_k,
        )
        self.synthesizer = GroundedSynthesizer(
            llm_provider=self.settings.effective_llm_provider(),
            anthropic_api_key=self.settings.anthropic_api_key,
            anthropic_model=self.settings.anthropic_model,
            openai_api_key=self.settings.openai_api_key,
            openai_model=self.settings.openai_model,
            refusal_threshold=self.settings.refusal_threshold,
        )
        self.refresh_sparse_index()

    def refresh_sparse_index(self) -> int:
        """Synchronize the in-memory BM25 index with the backing store."""
        chunks = self.store.list_chunks()
        self.bm25.index(chunks)
        return len(chunks)

    def ingest_text(
        self,
        text: str,
        filename: str,
        source_path: str | None = None,
        doc_id: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> DocumentUploadResponse:
        """Chunk, embed, deduplicate via SHA-256, and store a document."""
        parsed = chunk_document(
            text=text,
            filename=filename,
            source_path=source_path or filename,
            doc_id=doc_id,
            chunk_size=chunk_size or self.settings.chunk_size,
            chunk_overlap=chunk_overlap if chunk_overlap is not None else self.settings.chunk_overlap,
        )

        # Fast-path SHA-256 deduplication check before computing embeddings
        existing = self.store.get_document_by_hash(parsed.content_hash)
        if existing is not None:
            return DocumentUploadResponse(
                doc_id=existing.doc_id,
                title=existing.title,
                content_hash=existing.content_hash,
                chunk_count=existing.chunk_count,
                deduplicated=True,
                message="Document already indexed (matching SHA-256 hash). Skipped duplicate ingestion.",
            )

        texts_to_embed = [f"{c.section} {c.content}" for c in parsed.chunks]
        embeddings = self.embedder.embed_texts(texts_to_embed)
        record, deduplicated = self.store.upsert_document(parsed, embeddings)
        self.refresh_sparse_index()

        return DocumentUploadResponse(
            doc_id=record.doc_id,
            title=record.title,
            content_hash=record.content_hash,
            chunk_count=record.chunk_count,
            deduplicated=deduplicated,
            message=(
                "Document already indexed (matching SHA-256 hash)."
                if deduplicated
                else f"Indexed {record.chunk_count} chunks from {record.doc_id}."
            ),
        )

    def ingest_bytes(
        self,
        filename: str,
        raw_bytes: bytes,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> DocumentUploadResponse:
        """Extract text from uploaded .md, .txt, or .pdf bytes and ingest it."""
        text = extract_text_from_bytes(filename=filename, raw_bytes=raw_bytes)
        return self.ingest_text(
            text=text,
            filename=filename,
            source_path=f"upload://{filename}",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def seed_corpus(self, corpus_dir: Path | None = None) -> list[DocumentUploadResponse]:
        """Idempotently ingest all Markdown/TXT/PDF files in the seed corpus directory."""
        directory = corpus_dir or self.settings.seed_corpus_dir
        if not directory.exists():
            return []

        results: list[DocumentUploadResponse] = []
        supported = {".md", ".markdown", ".txt", ".pdf"}
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix.lower() in supported:
                raw = path.read_bytes()
                text = extract_text_from_bytes(path.name, raw)
                res = self.ingest_text(
                    text=text,
                    filename=path.name,
                    source_path=str(path),
                )
                results.append(res)
        return results

    def list_documents(self) -> list[DocumentRecord]:
        return self.store.list_documents()

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document and rebuild the sparse BM25 index."""
        deleted = self.store.delete_document(doc_id)
        if deleted:
            self.refresh_sparse_index()
        return deleted

    def query(
        self,
        question: str,
        retrieval_method: RetrievalMethod = "hybrid_rerank",
        top_k: int | None = None,
    ) -> RAGQueryResponse:
        """Execute end-to-end retrieval, refusal guarding, and grounded answer synthesis."""
        started = time.perf_counter()
        k = top_k or self.settings.default_top_k
        evidence = self.retriever.retrieve(
            query=question,
            method=retrieval_method,
            top_k=k,
        )
        synthesis = self.synthesizer.synthesize(
            question=question,
            evidence=evidence,
            retrieval_method=retrieval_method,
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

        return RAGQueryResponse(
            question=question,
            answer=synthesis.answer,
            grounded=synthesis.grounded,
            refused=synthesis.refused,
            refusal_reason=synthesis.refusal_reason,
            citations=synthesis.citations,
            citation_audit=synthesis.citation_audit,
            evidence=evidence,
            retrieval_method=retrieval_method,
            llm_provider=synthesis.llm_provider,
            embedding_provider=self.embedder.provider_name,
            latency_ms=elapsed_ms,
            tokens=synthesis.tokens,
            estimated_cost_usd=synthesis.estimated_cost_usd,
        )
