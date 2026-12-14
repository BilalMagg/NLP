"""Tests for provider parsing, retries and the sovereign guard."""

from __future__ import annotations

import json

import httpx
import pytest

from config import Settings
from embeddings import (
    EmbeddingConfigurationError,
    EmbeddingError,
    GeminiEmbeddingProvider,
    HuggingFaceEmbeddingProvider,
    OllamaEmbeddingProvider,
    OpenAICompatibleEmbeddingProvider,
    build_embedding_provider,
)


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_gemini_batch_and_query_parsing() -> None:
    calls: list[tuple[str, str | None, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(
            (
                request.url.path,
                request.headers.get("x-goog-api-key"),
                request.url.params.get("key"),
            )
        )
        if request.url.path.endswith(":batchEmbedContents"):
            payload = json.loads(request.content)
            count = len(payload["requests"])
            return httpx.Response(
                200,
                json={
                    "embeddings": [
                        {"values": [float(index), 1.0, 0.5]}
                        for index in range(count)
                    ]
                },
            )
        if request.url.path.endswith(":embedContent"):
            return httpx.Response(
                200, json={"embedding": {"values": [0.25, 0.5, 0.75]}}
            )
        return httpx.Response(404)

    client = _client(handler)
    provider = GeminiEmbeddingProvider(
        api_key="secret",
        model="gemini-embedding-001",
        dimension=3,
        base_url="https://gemini.test/v1beta",
        client=client,
        batch_size=2,
    )
    vectors = provider.embed_documents(["a", "b", "c"])
    assert vectors == [[0.0, 1.0, 0.5], [1.0, 1.0, 0.5], [0.0, 1.0, 0.5]]
    assert provider.embed_query("question") == [0.25, 0.5, 0.75]
    assert {
        call[0] for call in calls if "batch" in call[0]
    } == {"/v1beta/models/gemini-embedding-001:batchEmbedContents"}
    # The key must travel in a header, never in the URL (and thus never in logs).
    assert all(header == "secret" for _, header, _ in calls)
    assert all(query_key is None for _, _, query_key in calls)
    provider.close()


def test_gemini_requires_api_key() -> None:
    with pytest.raises(EmbeddingConfigurationError, match="GEMINI_API_KEY"):
        GeminiEmbeddingProvider(api_key=None, model="m", dimension=3)


def test_openai_compatible_sorts_by_index_and_sends_auth() -> None:
    seen: dict[str, str | None] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [2.0, 2.0]},
                    {"index": 0, "embedding": [1.0, 1.0]},
                ]
            },
        )

    provider = OpenAICompatibleEmbeddingProvider(
        model="m",
        base_url="http://127.0.0.1:8000/v1",
        api_key="token",
        dimension=2,
        client=_client(handler),
        batch_size=2,
    )
    assert provider.embed_documents(["a", "b"]) == [[1.0, 1.0], [2.0, 2.0]]
    assert seen == {
        "path": "/v1/embeddings",
        "auth": "Bearer token",
    }
    provider.close()


def test_openai_compatible_adds_v1_when_missing() -> None:
    provider = OpenAICompatibleEmbeddingProvider(
        model="m",
        base_url="http://localhost:9000",
        dimension=2,
        client=_client(lambda request: httpx.Response(200, json={"data": []})),
    )
    assert provider._endpoint() == "http://localhost:9000/v1/embeddings"
    provider.close()


def test_ollama_batch_parsing() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/embed"
        payload = json.loads(request.content)
        assert payload["model"] == "bge-m3"
        assert payload["input"] == ["a", "b"]
        return httpx.Response(200, json={"embeddings": [[1.0, 2.0], [3.0, 4.0]]})

    provider = OllamaEmbeddingProvider(
        model="bge-m3",
        dimension=2,
        base_url="http://ollama.test:11434",
        client=_client(handler),
        batch_size=2,
    )
    assert provider.embed_documents(["a", "b"]) == [[1.0, 2.0], [3.0, 4.0]]
    provider.close()


def test_huggingface_uses_cls_token_for_token_level_output() -> None:
    seen: dict[str, str | None] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(
            200,
            json=[
                [[0.1, 0.2], [9.0, 9.0]],
                [[0.3, 0.4], [8.0, 8.0]],
            ],
        )

    provider = HuggingFaceEmbeddingProvider(
        model="BAAI/bge-m3",
        token="hf_token",
        dimension=2,
        base_url="https://router.huggingface.co",
        client=_client(handler),
        batch_size=2,
    )
    assert provider.embed_documents(["a", "b"]) == [[0.1, 0.2], [0.3, 0.4]]
    assert seen["auth"] == "Bearer hf_token"
    assert (
        seen["url"]
        == "https://router.huggingface.co/hf-inference/models/BAAI/bge-m3/"
        "pipeline/feature-extraction"
    )
    provider.close()


def test_provider_rejects_inconsistent_vector_count() -> None:
    provider = OllamaEmbeddingProvider(
        model="bge-m3",
        dimension=2,
        base_url="http://ollama.test",
        client=_client(
            lambda request: httpx.Response(200, json={"embeddings": [[1.0, 2.0]]})
        ),
    )
    with pytest.raises(EmbeddingError, match="expected 2 embeddings"):
        provider.embed_documents(["a", "b"])
    provider.close()


def _settings(**overrides: object) -> Settings:
    values = {
        "app_env": "dev",
        "embedding_provider": "gemini",
        "gemini_api_key": "key",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def test_factory_builds_configured_provider() -> None:
    provider = build_embedding_provider(_settings())
    assert isinstance(provider, GeminiEmbeddingProvider)
    provider.close()

    ollama = build_embedding_provider(
        _settings(embedding_provider="ollama", ollama_url="http://localhost:11434")
    )
    assert isinstance(ollama, OllamaEmbeddingProvider)
    ollama.close()


@pytest.mark.parametrize("provider", ["gemini", "huggingface"])
def test_sovereign_mode_rejects_cloud_providers(provider: str) -> None:
    with pytest.raises(EmbeddingConfigurationError, match="forbids"):
        build_embedding_provider(
            _settings(
                app_env="sovereign",
                embedding_provider=provider,
                hf_token="token",
            )
        )


def test_sovereign_mode_accepts_local_ollama() -> None:
    provider = build_embedding_provider(
        _settings(
            app_env="sovereign",
            embedding_provider="ollama",
            ollama_url="http://ollama:11434",
        )
    )
    assert isinstance(provider, OllamaEmbeddingProvider)
    provider.close()


def test_sovereign_mode_rejects_remote_openai_endpoint() -> None:
    with pytest.raises(EmbeddingConfigurationError, match="local/private"):
        build_embedding_provider(
            _settings(
                app_env="sovereign",
                embedding_provider="openai_compatible",
                openai_base_url="https://api.openai.com/v1",
                openai_model="m",
                embedding_dim=4,
            )
        )


def test_sovereign_mode_accepts_local_openai_endpoint() -> None:
    provider = build_embedding_provider(
        _settings(
            app_env="sovereign",
            embedding_provider="openai_compatible",
            openai_base_url="http://127.0.0.1:8001/v1",
            openai_model="local-model",
            embedding_dim=4,
        )
    )
    assert isinstance(provider, OpenAICompatibleEmbeddingProvider)
    provider.close()


def test_gemini_factory_requires_key() -> None:
    settings = _settings(gemini_api_key=None)
    with pytest.raises(EmbeddingConfigurationError, match="GEMINI_API_KEY"):
        build_embedding_provider(settings)
