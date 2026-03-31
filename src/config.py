"""
ScholarPipe Configuration Module

Centralised settings loaded from environment variables / .env file.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings


_ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application-wide settings loaded from env vars / .env."""

    # ── LLM Provider ──────────────────────────────────────────────
    llm_provider: Literal["openai", "anthropic"] = "openai"
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 4096

    openai_api_key: str = ""
    anthropic_api_key: str = ""

    # ── Embedding ─────────────────────────────────────────────────
    embedding_model: str = "BAAI/bge-large-en-v1.5"

    # ── ChromaDB ──────────────────────────────────────────────────
    chroma_persist_dir: str = str(_ROOT_DIR / "data" / "embeddings")
    chroma_collection_name: str = "scholarpipe_papers"

    # ── Grobid ────────────────────────────────────────────────────
    grobid_url: str = "http://localhost:8070"
    grobid_enabled: bool = False

    # ── Paths ─────────────────────────────────────────────────────
    upload_dir: str = str(_ROOT_DIR / "data" / "uploads")
    processed_dir: str = str(_ROOT_DIR / "data" / "processed")
    max_upload_size_mb: int = 50

    # ── Chunking ──────────────────────────────────────────────────
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # ── Server ────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    streamlit_port: int = 8501

    model_config = {
        "env_file": str(_ROOT_DIR / ".env"),
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }

    # ── Derived helpers ───────────────────────────────────────────
    @property
    def root_dir(self) -> Path:
        return _ROOT_DIR

    def ensure_dirs(self) -> None:
        """Create required directories if they don't exist."""
        for d in (self.upload_dir, self.processed_dir, self.chroma_persist_dir):
            Path(d).mkdir(parents=True, exist_ok=True)


# Singleton instance
settings = Settings()
