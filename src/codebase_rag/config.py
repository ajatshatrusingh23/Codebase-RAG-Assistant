"""Settings, read from environment variables (or a local .env file)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://rag:rag@localhost:5433/rag"
    # Cloned repositories and the embedding model cache live here.
    data_dir: Path = Path("data")

    # Local ONNX embedding model (no API key needed). The schema stores 384-dimensional
    # vectors, so a replacement model must produce 384 dimensions too.
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = 32

    # Claude settings for the question-answering agent.
    llm_model: str = "claude-opus-5-5"
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "high"
    llm_max_tokens: int = 16000
    agent_max_tool_rounds: int = 8
    conversation_history_messages: int = 10

    # Retrieval: how many candidates each retriever contributes to fusion, and the RRF constant.
    search_candidates: int = 50
    rrf_k: int = 60

    max_file_bytes: int = 400_000
    # Allow indexing local paths (used by tests); the API only accepts https URLs by default.
    allow_local_repos: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
