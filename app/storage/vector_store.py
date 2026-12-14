from __future__ import annotations

import json
import sqlite3
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from app.ingestion.chunker import ParsedDocument
from app.schemas import DocumentRecord


@dataclass(frozen=True)
class StoredChunk:
    """Persisted chunk with its normalized dense embedding vector."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    chunk_index: int
    content: str
    content_hash: str
    embedding: list[float]


class VectorStore(ABC):
    """Repository abstraction over SQLite and PostgreSQL + pgvector."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Short identifier for telemetry and health reporting."""

    @abstractmethod
    def init_schema(self) -> None:
        """Create required tables and indexes idempotently."""

    @abstractmethod
    def get_document_by_hash(self, content_hash: str) -> DocumentRecord | None:
        """Return an existing document if its SHA-256 content hash is already stored."""

    @abstractmethod
    def upsert_document(
        self,
        doc: ParsedDocument,
        embeddings: list[list[float]],
    ) -> tuple[DocumentRecord, bool]:
        """Store a parsed document and its chunk embeddings, deduplicating by SHA-256."""

    @abstractmethod
    def list_documents(self) -> list[DocumentRecord]:
        """List all indexed documents ordered by creation time."""

    @abstractmethod
    def list_chunks(self) -> list[StoredChunk]:
        """Return all stored chunks for sparse indexing or inspection."""

    @abstractmethod
    def vector_search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
    ) -> list[tuple[StoredChunk, float]]:
        """Return top_k chunks ranked by cosine similarity."""

    @abstractmethod
    def delete_document(self, doc_id: str) -> bool:
        """Delete a document and its chunks by doc_id. Returns True if a record was removed."""

    @abstractmethod
    def clear(self) -> None:
        """Delete all stored documents and chunks."""


class SQLiteVectorStore(VectorStore):
    """Zero-dependency SQLite + NumPy cosine similarity repository for local and CI runs."""

    def __init__(self, db_path: str, embedding_dim: int = 384) -> None:
        self._db_path = db_path
        self._embedding_dim = embedding_dim
        self._memory_conn: sqlite3.Connection | None = None
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @property
    def backend_name(self) -> str:
        return "sqlite"

    def _connect(self) -> sqlite3.Connection:
        if self._db_path == ":memory:":
            if self._memory_conn is None:
                self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
                self._memory_conn.row_factory = sqlite3.Row
                self._memory_conn.execute("PRAGMA foreign_keys = ON;")
            return self._memory_conn
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _close_if_needed(self, conn: sqlite3.Connection) -> None:
        if self._db_path != ":memory:":
            conn.close()

    def init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    content_hash TEXT NOT NULL UNIQUE,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    section TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_sqlite_chunks_doc_id
                    ON chunks(doc_id);
                """
            )
            conn.commit()
        finally:
            self._close_if_needed(conn)

    def get_document_by_hash(self, content_hash: str) -> DocumentRecord | None:
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT doc_id, title, source_path, content_hash, chunk_count, created_at
                FROM documents
                WHERE content_hash = ?
                """,
                (content_hash,),
            ).fetchone()
            if not row:
                return None
            return DocumentRecord(**dict(row))
        finally:
            self._close_if_needed(conn)

    def upsert_document(
        self,
        doc: ParsedDocument,
        embeddings: list[list[float]],
    ) -> tuple[DocumentRecord, bool]:
        if len(doc.chunks) != len(embeddings):
            raise ValueError("Number of embeddings must match number of chunks.")

        existing = self.get_document_by_hash(doc.content_hash)
        if existing is not None:
            return existing, True

        now_iso = datetime.now(timezone.utc).isoformat()
        conn = self._connect()
        try:
            # Replace prior version if the same doc_id is re-uploaded with modified content.
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc.doc_id,))
            conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc.doc_id,))

            conn.execute(
                """
                INSERT INTO documents (doc_id, title, source_path, content_hash, chunk_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    doc.doc_id,
                    doc.title,
                    doc.source_path,
                    doc.content_hash,
                    len(doc.chunks),
                    now_iso,
                ),
            )

            chunk_rows = [
                (
                    chunk.chunk_id,
                    chunk.doc_id,
                    chunk.title,
                    chunk.section,
                    chunk.chunk_index,
                    chunk.content,
                    chunk.content_hash,
                    json.dumps(emb),
                    now_iso,
                )
                for chunk, emb in zip(doc.chunks, embeddings, strict=True)
            ]
            conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, title, section, chunk_index,
                    content, content_hash, embedding_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                chunk_rows,
            )
            conn.commit()
        finally:
            self._close_if_needed(conn)

        record = DocumentRecord(
            doc_id=doc.doc_id,
            title=doc.title,
            source_path=doc.source_path,
            content_hash=doc.content_hash,
            chunk_count=len(doc.chunks),
            created_at=now_iso,
        )
        return record, False

    def list_documents(self) -> list[DocumentRecord]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT doc_id, title, source_path, content_hash, chunk_count, created_at
                FROM documents
                ORDER BY doc_id ASC
                """
            ).fetchall()
            return [DocumentRecord(**dict(row)) for row in rows]
        finally:
            self._close_if_needed(conn)

    def list_chunks(self) -> list[StoredChunk]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT chunk_id, doc_id, title, section, chunk_index, content, content_hash, embedding_json
                FROM chunks
                ORDER BY doc_id ASC, chunk_index ASC
                """
            ).fetchall()
            return [
                StoredChunk(
                    chunk_id=row["chunk_id"],
                    doc_id=row["doc_id"],
                    title=row["title"],
                    section=row["section"],
                    chunk_index=row["chunk_index"],
                    content=row["content"],
                    content_hash=row["content_hash"],
                    embedding=json.loads(row["embedding_json"]),
                )
                for row in rows
            ]
        finally:
            self._close_if_needed(conn)

    def vector_search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
    ) -> list[tuple[StoredChunk, float]]:
        chunks = self.list_chunks()
        if not chunks:
            return []

        query_vec = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(query_vec))
        if q_norm == 0.0:
            return [(chunk, 0.0) for chunk in chunks[:top_k]]
        query_vec = query_vec / q_norm

        matrix = np.asarray([c.embedding for c in chunks], dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        matrix = matrix / norms

        scores = matrix @ query_vec
        ranked_indices = np.argsort(-scores)[:top_k]
        return [(chunks[int(idx)], max(0.0, float(scores[int(idx)]))) for idx in ranked_indices]

    def delete_document(self, doc_id: str) -> bool:
        conn = self._connect()
        try:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            conn.commit()
            return cur.rowcount > 0
        finally:
            self._close_if_needed(conn)

    def clear(self) -> None:
        conn = self._connect()
        try:
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM documents")
            conn.commit()
        finally:
            self._close_if_needed(conn)


class PgVectorStore(VectorStore):
    """PostgreSQL + pgvector (HNSW cosine index + tsvector GIN full-text) repository."""

    def __init__(self, database_url: str, embedding_dim: int = 384) -> None:
        # Normalize SQLAlchemy-style URLs (postgresql+psycopg://) to libpq DSN (postgresql://)
        self._dsn = database_url.replace("postgresql+psycopg://", "postgresql://", 1)
        self._embedding_dim = embedding_dim
        self.init_schema()

    @property
    def backend_name(self) -> str:
        return "pgvector"

    def _connect(self):
        try:
            import psycopg
            from pgvector.psycopg import register_vector
            from psycopg.rows import dict_row
        except ImportError as exc:
            raise RuntimeError(
                "PostgreSQL backend requires psycopg and pgvector packages."
            ) from exc

        conn = psycopg.connect(self._dsn, row_factory=dict_row)
        register_vector(conn)
        return conn

    def init_schema(self) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS documents (
                        doc_id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        source_path TEXT NOT NULL,
                        content_hash TEXT NOT NULL UNIQUE,
                        chunk_count INTEGER NOT NULL DEFAULT 0,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );

                    CREATE TABLE IF NOT EXISTS chunks (
                        chunk_id TEXT PRIMARY KEY,
                        doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                        title TEXT NOT NULL,
                        section TEXT NOT NULL,
                        chunk_index INTEGER NOT NULL,
                        content TEXT NOT NULL,
                        content_hash TEXT NOT NULL,
                        embedding vector({self._embedding_dim}) NOT NULL,
                        tsv tsvector GENERATED ALWAYS AS (
                            setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
                            setweight(to_tsvector('english', coalesce(section, '')), 'A') ||
                            setweight(to_tsvector('english', coalesce(content, '')), 'B')
                        ) STORED,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );

                    CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
                        ON chunks USING hnsw (embedding vector_cosine_ops)
                        WITH (m = 16, ef_construction = 64);

                    CREATE INDEX IF NOT EXISTS idx_chunks_tsv_gin
                        ON chunks USING gin (tsv);

                    CREATE INDEX IF NOT EXISTS idx_chunks_doc_id
                        ON chunks (doc_id);
                    """
                )
            conn.commit()

    def get_document_by_hash(self, content_hash: str) -> DocumentRecord | None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT doc_id, title, source_path, content_hash, chunk_count,
                           to_char(created_at AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"Z"') AS created_at
                    FROM documents
                    WHERE content_hash = %s
                    """,
                    (content_hash,),
                )
                row = cur.fetchone()
                return DocumentRecord(**row) if row else None

    def upsert_document(
        self,
        doc: ParsedDocument,
        embeddings: list[list[float]],
    ) -> tuple[DocumentRecord, bool]:
        if len(doc.chunks) != len(embeddings):
            raise ValueError("Number of embeddings must match number of chunks.")

        existing = self.get_document_by_hash(doc.content_hash)
        if existing is not None:
            return existing, True

        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM chunks WHERE doc_id = %s", (doc.doc_id,))
                cur.execute("DELETE FROM documents WHERE doc_id = %s", (doc.doc_id,))
                cur.execute(
                    """
                    INSERT INTO documents (doc_id, title, source_path, content_hash, chunk_count)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (doc.doc_id, doc.title, doc.source_path, doc.content_hash, len(doc.chunks)),
                )
                for chunk, emb in zip(doc.chunks, embeddings, strict=True):
                    cur.execute(
                        """
                        INSERT INTO chunks (
                            chunk_id, doc_id, title, section, chunk_index,
                            content, content_hash, embedding
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            chunk.chunk_id,
                            chunk.doc_id,
                            chunk.title,
                            chunk.section,
                            chunk.chunk_index,
                            chunk.content,
                            chunk.content_hash,
                            emb,
                        ),
                    )
            conn.commit()

        record = DocumentRecord(
            doc_id=doc.doc_id,
            title=doc.title,
            source_path=doc.source_path,
            content_hash=doc.content_hash,
            chunk_count=len(doc.chunks),
            created_at=now_iso,
        )
        return record, False

    def list_documents(self) -> list[DocumentRecord]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT doc_id, title, source_path, content_hash, chunk_count,
                           to_char(created_at AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"Z"') AS created_at
                    FROM documents
                    ORDER BY doc_id ASC
                    """
                )
                return [DocumentRecord(**row) for row in cur.fetchall()]

    def list_chunks(self) -> list[StoredChunk]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT chunk_id, doc_id, title, section, chunk_index, content, content_hash, embedding
                    FROM chunks
                    ORDER BY doc_id ASC, chunk_index ASC
                    """
                )
                return [
                    StoredChunk(
                        chunk_id=row["chunk_id"],
                        doc_id=row["doc_id"],
                        title=row["title"],
                        section=row["section"],
                        chunk_index=row["chunk_index"],
                        content=row["content"],
                        content_hash=row["content_hash"],
                        embedding=[float(x) for x in row["embedding"]],
                    )
                    for row in cur.fetchall()
                ]

    def vector_search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
    ) -> list[tuple[StoredChunk, float]]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT chunk_id, doc_id, title, section, chunk_index, content, content_hash, embedding,
                           GREATEST(0.0, 1.0 - (embedding <=> %s::vector)) AS cosine_score
                    FROM chunks
                    ORDER BY embedding <=> %s::vector ASC
                    LIMIT %s
                    """,
                    (query_embedding, query_embedding, top_k),
                )
                results: list[tuple[StoredChunk, float]] = []
                for row in cur.fetchall():
                    chunk = StoredChunk(
                        chunk_id=row["chunk_id"],
                        doc_id=row["doc_id"],
                        title=row["title"],
                        section=row["section"],
                        chunk_index=row["chunk_index"],
                        content=row["content"],
                        content_hash=row["content_hash"],
                        embedding=[float(x) for x in row["embedding"]],
                    )
                    results.append((chunk, float(row["cosine_score"])))
                return results

    def delete_document(self, doc_id: str) -> bool:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM chunks WHERE doc_id = %s", (doc_id,))
                cur.execute("DELETE FROM documents WHERE doc_id = %s", (doc_id,))
                deleted = cur.rowcount > 0
            conn.commit()
        return deleted

    def clear(self) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM chunks")
                cur.execute("DELETE FROM documents")
            conn.commit()


def create_vector_store(database_url: str, embedding_dim: int = 384) -> VectorStore:
    """Instantiate the configured vector store backend from DATABASE_URL."""
    url = database_url.strip()
    if url.startswith(("postgresql://", "postgresql+psycopg://", "postgres://")):
        return PgVectorStore(database_url=url, embedding_dim=embedding_dim)

    if url.startswith("sqlite:///"):
        raw_path = url[len("sqlite:///") :]
        db_path = ":memory:" if raw_path == ":memory:" else raw_path
        return SQLiteVectorStore(db_path=db_path, embedding_dim=embedding_dim)

    if url == ":memory:":
        return SQLiteVectorStore(db_path=":memory:", embedding_dim=embedding_dim)

    raise ValueError(
        f"Unsupported DATABASE_URL '{database_url}'. Use sqlite:///... or postgresql+psycopg://..."
    )
