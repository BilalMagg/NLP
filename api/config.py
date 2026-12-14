"""Application configuration for the Sprint 1 ingestion stack.

The same settings object is used by:
- the FastAPI health endpoint,
- the ingestion CLI,
- the search CLI,
- the unit/integration tests.

All values can be overridden through environment variables or a local ``.env``
file (see ``.env.example``).  Secrets are never hard-coded and ``.env`` is
ignored by Git.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Runtime mode ---------------------------------------------------------
    app_env: Literal["dev", "sovereign"] = "dev"
    log_level: str = "INFO"

    # Qdrant ---------------------------------------------------------------
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    collection_name: str = "protocoles"

    # Embeddings -----------------------------------------------------------
    embedding_provider: Literal[
        "gemini", "huggingface", "ollama", "openai_compatible"
    ] = "gemini"
    # Generic override.  When empty, the provider-specific default is used.
    embedding_model: str | None = None
    # Generic override.  When empty, the provider default is used.
    embedding_dim: int | None = Field(default=None, ge=1)

    gemini_api_key: str | None = None
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_model: str = "gemini-embedding-001"
    gemini_dim: int = 768

    hf_token: str | None = None
    hf_base_url: str = "https://api-inference.huggingface.co"
    hf_model: str = "BAAI/bge-m3"
    hf_dim: int = 1024

    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "bge-m3"
    ollama_dim: int = 1024

    openai_base_url: str | None = None
    openai_api_key: str | None = None
    openai_model: str | None = None

    # Ingestion ------------------------------------------------------------
    data_dir: Path = Path("data/protocoles")
    manifest_path: Path | None = None
    chunk_size: int = Field(default=1200, ge=200)
    chunk_overlap: int = Field(default=200, ge=0)
    min_chunk_size: int = Field(default=120, ge=0)
    embed_batch_size: int = Field(default=16, ge=1, le=256)
    # 0 disables throttling (local providers).  Gemini's free tier allows
    # roughly 100 embedding requests/minute, so .env.example sets 90.
    embed_requests_per_minute: int = Field(default=0, ge=0)
    embed_max_retries: int = Field(default=5, ge=0, le=20)
    request_timeout: float = Field(default=120.0, gt=0)

    # Sprint 2 (LLM).  Declared now so the switch is explicit and documented.
    llm_provider: str = "groq"
    groq_api_key: str | None = None

    @field_validator(
        "qdrant_api_key",
        "embedding_model",
        "embedding_dim",
        "gemini_api_key",
        "hf_token",
        "openai_base_url",
        "openai_api_key",
        "openai_model",
        "manifest_path",
        "groq_api_key",
        mode="before",
    )
    @classmethod
    def _blank_optional_to_none(cls, value: object) -> object:
        """Treat empty values from ``.env`` as unset.

        ``.env.example`` intentionally ships empty placeholders such as
        ``EMBEDDING_DIM=`` or ``GEMINI_API_KEY=``.  Without this conversion,
        pydantic would try to parse the empty string as an int (or a path) and
        fail at import time.
        """

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("log_level")
    @classmethod
    def _normalise_log_level(cls, value: str) -> str:
        value = value.upper().strip()
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if value not in allowed:
            raise ValueError(f"LOG_LEVEL must be one of {sorted(allowed)}")
        return value

    @model_validator(mode="after")
    def _validate_chunking(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.min_chunk_size > self.chunk_size:
            raise ValueError("MIN_CHUNK_SIZE must be <= CHUNK_SIZE")
        return self

    @property
    def resolved_manifest_path(self) -> Path:
        return self.manifest_path or (self.data_dir / "manifest.json")

    @property
    def resolved_embedding_model(self) -> str:
        if self.embedding_model:
            return self.embedding_model
        defaults = {
            "gemini": self.gemini_model,
            "huggingface": self.hf_model,
            "ollama": self.ollama_model,
            "openai_compatible": self.openai_model,
        }
        model = defaults.get(self.embedding_provider)
        if not model:
            raise ValueError(
                "EMBEDDING_MODEL (or OPENAI_MODEL) must be set for "
                "the openai_compatible provider"
            )
        return model

    @property
    def resolved_embedding_dim(self) -> int | None:
        if self.embedding_dim is not None:
            return self.embedding_dim
        defaults = {
            "gemini": self.gemini_dim,
            "huggingface": self.hf_dim,
            "ollama": self.ollama_dim,
        }
        return defaults.get(self.embedding_provider)


def get_settings(**overrides: object) -> Settings:
    """Return settings, allowing tests/CLIs to override a few values."""

    if not overrides:
        return Settings()
    return Settings(**overrides)
