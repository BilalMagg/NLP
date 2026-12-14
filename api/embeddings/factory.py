"""Build the configured embedding provider and enforce the sovereign guard."""

from __future__ import annotations

import ipaddress
from urllib.parse import urlparse

import httpx

from config import Settings
from embeddings.base import (
    EmbeddingConfigurationError,
    EmbeddingProvider,
)
from embeddings.gemini import GeminiEmbeddingProvider
from embeddings.huggingface import HuggingFaceEmbeddingProvider
from embeddings.ollama import OllamaEmbeddingProvider
from embeddings.openai_compatible import OpenAICompatibleEmbeddingProvider

_CLOUD_PROVIDERS = {"gemini", "huggingface"}


def _is_local_endpoint(url: str) -> bool:
    """True for loopback, private LAN, mDNS and Docker-internal hosts."""

    parsed = urlparse(url if "://" in url else f"http://{url}")
    host = (parsed.hostname or "").lower()
    if not host:
        return False
    if host in {"localhost", "host.docker.internal", "qdrant", "ollama"}:
        return True
    if host.endswith((".local", ".internal", ".lan")):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or address.is_private


def assert_sovereign_compatible(settings: Settings) -> None:
    """Reject any configuration that would send documents to a cloud API."""

    if settings.app_env != "sovereign":
        return

    provider = settings.embedding_provider
    if provider in _CLOUD_PROVIDERS:
        raise EmbeddingConfigurationError(
            f"APP_ENV=sovereign forbids EMBEDDING_PROVIDER={provider}. "
            "Use EMBEDDING_PROVIDER=ollama with bge-m3, or a local "
            "openai_compatible endpoint on localhost/private network."
        )

    if provider == "ollama":
        if not _is_local_endpoint(settings.ollama_url):
            raise EmbeddingConfigurationError(
                "APP_ENV=sovereign requires OLLAMA_URL to point to a local "
                f"or private host, got {settings.ollama_url!r}."
            )
        return

    if provider == "openai_compatible":
        if not settings.openai_base_url:
            raise EmbeddingConfigurationError(
                "APP_ENV=sovereign requires OPENAI_BASE_URL when using the "
                "openai_compatible provider."
            )
        if not _is_local_endpoint(settings.openai_base_url):
            raise EmbeddingConfigurationError(
                "APP_ENV=sovereign requires OPENAI_BASE_URL to point to a "
                f"local/private host, got {settings.openai_base_url!r}."
            )
        return

    raise EmbeddingConfigurationError(
        f"APP_ENV=sovereign does not support EMBEDDING_PROVIDER={provider}."
    )


def build_embedding_provider(
    settings: Settings,
    *,
    client: httpx.Client | None = None,
) -> EmbeddingProvider:
    """Instantiate the provider selected by ``EMBEDDING_PROVIDER``."""

    assert_sovereign_compatible(settings)

    provider = settings.embedding_provider
    model = settings.resolved_embedding_model
    dimension = settings.resolved_embedding_dim
    common = {
        "model": model,
        "dimension": dimension,
        "timeout": settings.request_timeout,
        "max_retries": settings.embed_max_retries,
        "batch_size": settings.embed_batch_size,
        "client": client,
    }

    if provider == "gemini":
        return GeminiEmbeddingProvider(
            api_key=settings.gemini_api_key,
            base_url=settings.gemini_base_url,
            **common,
        )
    if provider == "huggingface":
        return HuggingFaceEmbeddingProvider(
            token=settings.hf_token,
            base_url=settings.hf_base_url,
            **common,
        )
    if provider == "ollama":
        return OllamaEmbeddingProvider(
            base_url=settings.ollama_url,
            **common,
        )
    if provider == "openai_compatible":
        return OpenAICompatibleEmbeddingProvider(
            base_url=settings.openai_base_url or "",
            api_key=settings.openai_api_key,
            **common,
        )

    raise EmbeddingConfigurationError(
        f"Unknown EMBEDDING_PROVIDER={provider!r}. "
        "Expected gemini, huggingface, ollama or openai_compatible."
    )


def provider_name(settings: Settings) -> str:
    return f"{settings.embedding_provider}:{settings.resolved_embedding_model}"
