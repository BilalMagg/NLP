"""Embedding provider implementations and factory."""

from __future__ import annotations

from embeddings.base import (
    EmbeddingConfigurationError,
    EmbeddingError,
    EmbeddingProvider,
)
from embeddings.factory import (
    assert_sovereign_compatible,
    build_embedding_provider,
    provider_name,
)
from embeddings.gemini import GeminiEmbeddingProvider
from embeddings.huggingface import HuggingFaceEmbeddingProvider
from embeddings.ollama import OllamaEmbeddingProvider
from embeddings.openai_compatible import OpenAICompatibleEmbeddingProvider

__all__ = [
    "EmbeddingConfigurationError",
    "EmbeddingError",
    "EmbeddingProvider",
    "GeminiEmbeddingProvider",
    "HuggingFaceEmbeddingProvider",
    "OllamaEmbeddingProvider",
    "OpenAICompatibleEmbeddingProvider",
    "assert_sovereign_compatible",
    "build_embedding_provider",
    "provider_name",
]
