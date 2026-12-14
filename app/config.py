from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "RAG Eval Workbench"
    database_url: str = "sqlite:///./data/rag_workbench.db"

    embedding_provider: Literal["local", "openai"] = "local"
    embedding_dim: int = 384
    openai_embedding_model: str = "text-embedding-3-small"

    llm_provider: Literal["mock", "anthropic", "openai"] = "mock"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-5-20250929"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    chunk_size: int = 1000
    chunk_overlap: int = 150
    default_top_k: int = 3
    rrf_k: int = 60
    refusal_threshold: float = 0.22

    seed_corpus_dir: Path = Path("data/corpus")
    eval_golden_path: Path = Path("data/eval_golden.jsonl")
    eval_report_path: Path = Path("data/eval_latest.json")

    def effective_llm_provider(self) -> Literal["mock", "anthropic", "openai"]:
        """Fall back to mock synthesis cleanly if a live provider key is absent."""
        if self.llm_provider == "anthropic" and self.anthropic_api_key.strip():
            return "anthropic"
        if self.llm_provider == "openai" and self.openai_api_key.strip():
            return "openai"
        return "mock"

    def effective_embedding_provider(self) -> Literal["local", "openai"]:
        """Fall back to deterministic local embeddings if OpenAI key is absent."""
        if self.embedding_provider == "openai" and self.openai_api_key.strip():
            return "openai"
        return "local"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
