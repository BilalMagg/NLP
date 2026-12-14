"""OpenAI-compatible embeddings provider.

Works with any server exposing ``POST /v1/embeddings``: vLLM, LM Studio,
llama.cpp server, Mistral, Together, etc.  This keeps the door open for a
self-hosted embedding server without changing the ingestion code.
"""

from __future__ import annotations

from typing import Any

import httpx

from embeddings.base import (
    EmbeddingConfigurationError,
    EmbeddingError,
    EmbeddingProvider,
)


class OpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    name = "openai_compatible"

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str | None = None,
        dimension: int | None = None,
        timeout: float = 120.0,
        max_retries: int = 5,
        batch_size: int = 16,
        client: httpx.Client | None = None,
    ) -> None:
        if not base_url:
            raise EmbeddingConfigurationError(
                "OPENAI_BASE_URL is required when "
                "EMBEDDING_PROVIDER=openai_compatible"
            )
        if not model:
            raise EmbeddingConfigurationError(
                "OPENAI_MODEL is required when "
                "EMBEDDING_PROVIDER=openai_compatible"
            )
        super().__init__(
            model=model,
            dimension=dimension,
            timeout=timeout,
            max_retries=max_retries,
            client=client,
        )
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.batch_size = batch_size

    def _endpoint(self) -> str:
        # Accept both "http://host:port" and "http://host:port/v1".
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/embeddings"
        return f"{self.base_url}/v1/embeddings"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @staticmethod
    def _parse(data: Any, expected: int) -> list[list[float]]:
        if not isinstance(data, dict):
            raise EmbeddingError("openai_compatible: unexpected response shape")
        items = data.get("data")
        if not isinstance(items, list):
            raise EmbeddingError("openai_compatible: response has no 'data' list")

        # Servers are allowed to return items in any order; ``index`` is the
        # only reliable ordering key.
        ordered: list[tuple[int, list[float]]] = []
        for position, item in enumerate(items):
            if not isinstance(item, dict):
                raise EmbeddingError("openai_compatible: malformed item")
            embedding = item.get("embedding")
            if not isinstance(embedding, list):
                raise EmbeddingError("openai_compatible: item has no embedding")
            index = item.get("index", position)
            if not isinstance(index, int):
                index = position
            ordered.append((index, [float(value) for value in embedding]))

        ordered.sort(key=lambda pair: pair[0])
        vectors = [vector for _, vector in ordered]
        return EmbeddingProvider._check_vectors(
            vectors, expected, provider="openai_compatible"
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            data = self._request_json(
                "POST",
                self._endpoint(),
                headers=self._headers(),
                json={"model": self.model, "input": batch},
            )
            vectors.extend(self._parse(data, len(batch)))
        return vectors
