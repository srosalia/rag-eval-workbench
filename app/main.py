from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import Settings, get_settings
from app.ingestion.chunker import slugify_doc_id
from app.rag.pipeline import RAGPipeline
from app.schemas import (
    DocumentDeleteResponse,
    DocumentRecord,
    DocumentUploadResponse,
    EvalReportResponse,
    RAGQueryRequest,
    RAGQueryResponse,
)
from eval.run_rag_eval import load_latest_report, run_evaluation

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    app_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pipeline = RAGPipeline(settings=app_settings)
        pipeline.seed_corpus()
        app.state.pipeline = pipeline
        app.state.settings = app_settings
        yield

    app = FastAPI(
        title=app_settings.app_name,
        version="0.1.0",
        description="Hybrid-RAG search, citation grounding, refusal guarding, and offline benchmark workbench.",
        lifespan=lifespan,
    )

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    def _get_pipeline(request: Request) -> RAGPipeline:
        return request.app.state.pipeline

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_path = WEB_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Web UI assets not found.")
        return FileResponse(index_path)

    @app.get("/health")
    def health(request: Request) -> dict:
        pipeline = _get_pipeline(request)
        docs = pipeline.list_documents()
        chunks = pipeline.store.list_chunks()
        return {
            "status": "ok",
            "storage_backend": pipeline.store.backend_name,
            "llm_provider": pipeline.synthesizer.active_provider,
            "embedding_provider": pipeline.embedder.provider_name,
            "document_count": len(docs),
            "chunk_count": len(chunks),
            "refusal_threshold": pipeline.settings.refusal_threshold,
        }

    @app.post("/api/query", response_model=RAGQueryResponse)
    def query_rag(payload: RAGQueryRequest, request: Request) -> RAGQueryResponse:
        pipeline = _get_pipeline(request)
        return pipeline.query(
            question=payload.question,
            retrieval_method=payload.retrieval_method,
            top_k=payload.top_k,
        )

    @app.get("/api/documents", response_model=list[DocumentRecord])
    def list_documents(request: Request) -> list[DocumentRecord]:
        pipeline = _get_pipeline(request)
        return pipeline.list_documents()

    @app.post("/api/documents", response_model=DocumentUploadResponse)
    async def upload_document(
        request: Request,
        file: UploadFile | None = File(default=None),
        title: str | None = Form(default=None),
        pasted_text: str | None = Form(default=None),
        chunk_size: int | None = Form(default=None),
        chunk_overlap: int | None = Form(default=None),
    ) -> DocumentUploadResponse:
        pipeline = _get_pipeline(request)

        if chunk_size is not None and (chunk_size < 150 or chunk_size > 4000):
            raise HTTPException(status_code=422, detail="chunk_size must be between 150 and 4000.")
        resolved_size = chunk_size or pipeline.settings.chunk_size
        resolved_overlap = chunk_overlap if chunk_overlap is not None else pipeline.settings.chunk_overlap
        if resolved_overlap < 0 or resolved_overlap >= resolved_size:
            raise HTTPException(
                status_code=422,
                detail="chunk_overlap must be >= 0 and smaller than chunk_size.",
            )

        has_file = file is not None and bool(file.filename)
        clean_pasted = (pasted_text or "").strip()

        if not has_file and not clean_pasted:
            raise HTTPException(
                status_code=400,
                detail="Select a file or paste policy text before indexing.",
            )

        if has_file and file is not None:
            raw_bytes = await file.read()
            if not raw_bytes:
                raise HTTPException(status_code=400, detail="Uploaded file is empty.")
            try:
                return pipeline.ingest_bytes(
                    filename=file.filename or "uploaded.txt",
                    raw_bytes=raw_bytes,
                    chunk_size=resolved_size,
                    chunk_overlap=resolved_overlap,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        clean_title = (title or "").strip()
        text_payload = clean_pasted
        if clean_title and not text_payload.lstrip().startswith("# "):
            text_payload = f"# {clean_title}\n\n{text_payload}"
        derived_slug = slugify_doc_id(clean_title or "pasted_policy")
        filename = f"{derived_slug}.md"

        try:
            return pipeline.ingest_text(
                text=text_payload,
                filename=filename,
                source_path=f"paste://{filename}",
                chunk_size=resolved_size,
                chunk_overlap=resolved_overlap,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/documents/{doc_id}", response_model=DocumentDeleteResponse)
    def delete_document(doc_id: str, request: Request) -> DocumentDeleteResponse:
        pipeline = _get_pipeline(request)
        deleted = pipeline.delete_document(doc_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        return DocumentDeleteResponse(
            doc_id=doc_id,
            deleted=True,
            message=f"Deleted document '{doc_id}' and its chunks.",
        )

    @app.get("/api/eval/latest", response_model=EvalReportResponse)
    def get_latest_eval(request: Request) -> EvalReportResponse:
        pipeline = _get_pipeline(request)
        cached = load_latest_report(pipeline.settings.eval_report_path)
        if cached is not None:
            return cached
        return run_evaluation(
            pipeline=pipeline,
            golden_path=pipeline.settings.eval_golden_path,
            report_path=pipeline.settings.eval_report_path,
        )

    @app.post("/api/eval/run", response_model=EvalReportResponse)
    def trigger_eval_run(request: Request) -> EvalReportResponse:
        pipeline = _get_pipeline(request)
        return run_evaluation(
            pipeline=pipeline,
            golden_path=pipeline.settings.eval_golden_path,
            report_path=pipeline.settings.eval_report_path,
        )

    return app


app = create_app()
