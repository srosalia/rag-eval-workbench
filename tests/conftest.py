from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.rag.pipeline import RAGPipeline


@pytest.fixture
def isolated_settings(tmp_path: Path) -> Settings:
    """Provide an isolated SQLite settings instance for each test."""
    return Settings(
        database_url=f"sqlite:///{tmp_path / 'test_rag.db'}",
        embedding_provider="local",
        llm_provider="mock",
        eval_report_path=tmp_path / "eval_latest.json",
    )


@pytest.fixture
def seeded_pipeline(isolated_settings: Settings) -> RAGPipeline:
    """Return a RAGPipeline pre-seeded with the 4 compliance corpus documents."""
    pipeline = RAGPipeline(settings=isolated_settings)
    pipeline.seed_corpus()
    return pipeline


@pytest.fixture
def api_client(isolated_settings: Settings):
    """Return a FastAPI TestClient backed by an isolated SQLite database."""
    app = create_app(settings=isolated_settings)
    with TestClient(app) as client:
        yield client
