"""Tests for the Sprint 1 FastAPI service."""

from __future__ import annotations

from fastapi.testclient import TestClient

import main
from config import Settings


def _settings(**overrides: object) -> Settings:
    values = {
        "app_env": "dev",
        "qdrant_url": ":memory:",
        "embedding_provider": "ollama",
        "ollama_url": "http://127.0.0.1:9",
        "embed_max_retries": 0,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def _client(settings: Settings) -> TestClient:
    main.settings = settings
    return TestClient(main.app)


def test_root_exposes_service_metadata() -> None:
    with _client(_settings()) as client:
        response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["service"] == "assistant-secours-ia"
    assert body["sprint"] == 1
    assert body["fallback_emergency_numbers"]["Europe"] == ["112"]


def test_health_is_ok_when_qdrant_reachable_and_provider_valid() -> None:
    with _client(_settings()) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["qdrant"]["status"] == "ok"
    assert body["qdrant"]["collection"]["exists"] is False
    assert body["embeddings"]["provider"] == "ollama"


def test_health_reports_misconfigured_cloud_provider_without_crashing() -> None:
    with _client(
        _settings(embedding_provider="gemini", gemini_api_key=None)
    ) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["embeddings"]["status"] == "misconfigured"


def test_ready_returns_503_when_collection_is_missing() -> None:
    with _client(_settings()) as client:
        response = client.get("/ready")
    assert response.status_code == 503
    body = response.json()
    assert body["ready"] is False
    assert any("does not exist" in problem for problem in body["problems"])


def test_ready_returns_503_when_provider_is_misconfigured() -> None:
    with _client(
        _settings(embedding_provider="gemini", gemini_api_key=None)
    ) as client:
        response = client.get("/ready")
    assert response.status_code == 503
    assert any(
        "Embeddings:" in problem for problem in response.json()["problems"]
    )


def test_stats_reports_missing_collection() -> None:
    with _client(_settings()) as client:
        response = client.get("/stats")
    assert response.status_code == 200
    assert response.json() == {"exists": False, "name": "protocoles"}
