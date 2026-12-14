"""Sprint 1 FastAPI service.

Scope: health/readiness endpoints and collection introspection.  The RAG
endpoint and LangGraph flow arrive in Sprint 2; this service already exposes
the plumbing so the stack can be verified end to end.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from config import Settings, get_settings
from embeddings import EmbeddingConfigurationError, build_embedding_provider
from qdrant_store import (
    QdrantStoreError,
    collection_summary,
    create_client,
)

logger = logging.getLogger("api")

# Provider calls may carry credentials; keep HTTP client logs quiet.
for _noisy in ("httpx", "httpcore"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

settings: Settings = get_settings()

app = FastAPI(
    title="Assistant Secours IA",
    description=(
        "Assistant de premiers secours souverain — API Sprint 1 "
        "(santé de l'infrastructure et inspection de la base vectorielle)."
    ),
    version="0.1.0",
)

EMERGENCY_NUMBERS = {
    "Maroc": ["141 (SAMU)", "15 (Protection civile)"],
    "Europe": ["112"],
}


def _provider_status() -> dict[str, Any]:
    """Validate provider configuration without making a network call."""

    try:
        provider = build_embedding_provider(settings)
    except EmbeddingConfigurationError as exc:
        return {
            "status": "misconfigured",
            "provider": settings.embedding_provider,
            "error": str(exc),
        }
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "status": "error",
            "provider": settings.embedding_provider,
            "error": str(exc),
        }
    else:
        info = provider.health()
        provider.close()
        return info


def _qdrant_status() -> dict[str, Any]:
    try:
        client = create_client(
            settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            timeout=5.0,
        )
        try:
            summary = collection_summary(client, settings.collection_name)
        finally:
            client.close()
        return {"status": "ok", "collection": summary}
    except Exception as exc:
        return {
            "status": "unreachable",
            "url": settings.qdrant_url,
            "error": str(exc),
        }


@app.get("/", tags=["meta"])
def root() -> dict[str, Any]:
    return {
        "service": "assistant-secours-ia",
        "version": app.version,
        "environment": settings.app_env,
        "sprint": 1,
        "docs": "/docs",
        "fallback_emergency_numbers": EMERGENCY_NUMBERS,
    }


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    """Liveness probe.  Returns 200 even when dependencies are degraded."""

    qdrant = _qdrant_status()
    provider = _provider_status()
    healthy = qdrant["status"] == "ok" and provider.get("status") != "misconfigured"
    return {
        "status": "ok" if healthy else "degraded",
        "environment": settings.app_env,
        "qdrant": qdrant,
        "embeddings": provider,
    }


@app.get("/ready", tags=["ops"])
def ready() -> JSONResponse:
    """Readiness probe: collection exists, contains points, provider is valid."""

    qdrant = _qdrant_status()
    provider = _provider_status()

    problems: list[str] = []
    if qdrant["status"] != "ok":
        problems.append(f"Qdrant: {qdrant.get('error', qdrant['status'])}")
    else:
        collection = qdrant.get("collection", {})
        if not collection.get("exists"):
            problems.append(
                f"Collection {settings.collection_name!r} does not exist"
            )
        elif not collection.get("points"):
            problems.append(
                f"Collection {settings.collection_name!r} is empty; run ingestion"
            )
    if provider.get("status") == "misconfigured":
        problems.append(f"Embeddings: {provider.get('error')}")

    payload = {
        "ready": not problems,
        "environment": settings.app_env,
        "problems": problems,
        "qdrant": qdrant,
        "embeddings": provider,
    }
    return JSONResponse(status_code=200 if not problems else 503, content=payload)


@app.get("/stats", tags=["ops"])
def stats() -> JSONResponse:
    try:
        client = create_client(
            settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            timeout=5.0,
        )
        try:
            summary = collection_summary(client, settings.collection_name)
        finally:
            client.close()
    except QdrantStoreError as exc:
        return JSONResponse(
            status_code=503, content={"error": str(exc)}
        )
    except Exception as exc:
        return JSONResponse(
            status_code=503,
            content={"error": f"Qdrant unreachable: {exc}"},
        )
    return JSONResponse(content=summary)
