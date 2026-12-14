"""Google Gemini embedding provider (development mode)."""

from __future__ import annotations

from typing import Any

import httpx

from embeddings.base import (
    EmbeddingConfigurationError,
    EmbeddingError,
    EmbeddingProvider,
)


class GeminiEmbeddingProvider(EmbeddingProvider):
    name = "gemini"

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str,
        dimension: int | None = 768,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout: float = 120.0,
        max_retries: int = 5,
        batch_size: int = 16,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            raise EmbeddingConfigurationError(
                "GEMINI_API_KEY is required when EMBEDDING_PROVIDER=gemini. "
                "Create a key in Google AI Studio and put it in .env "
                "(never commit .env)."
            )
        super().__init__(
            model=model,
            dimension=dimension,
            timeout=timeout,
            max_retries=max_retries,
            client=client,
        )
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.batch_size = batch_size

    def _model_name(self) -> str:
        return self.model if self.model.startswith("models/") else f"models/{self.model}"

    def _auth_headers(self) -> dict[str, str]:
        """Send the key as a header so it never appears in request URLs/logs."""

        return {"x-goog-api-key": self.api_key}

    def _embedding_request(self, text: str, task_type: str) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self._model_name(),
            "content": {"parts": [{"text": text}]},
            "taskType": task_type,
        }
        if self.dimension is not None:
            request["outputDimensionality"] = self.dimension
        return request

    def _parse_embeddings(self, data: Any, expected: int) -> list[list[float]]:
        if not isinstance(data, dict):
            raise EmbeddingError("gemini: unexpected response shape")
        embeddings = data.get("embeddings")
        if embeddings is None and "embedding" in data:
            embeddings = [data["embedding"]]
        if not isinstance(embeddings, list):
            raise EmbeddingError("gemini: response does not contain embeddings")

        vectors: list[list[float]] = []
        for item in embeddings:
            if not isinstance(item, dict) or "values" not in item:
                raise EmbeddingError("gemini: malformed embedding item")
            values = item["values"]
            if not isinstance(values, list):
                raise EmbeddingError("gemini: embedding values are not a list")
            vectors.append([float(value) for value in values])
        return self._check_vectors(vectors, expected, provider="gemini")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        url = f"{self.base_url}/models/{self.model}:batchEmbedContents"
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            payload = {
                "requests": [
                    self._embedding_request(text, "RETRIEVAL_DOCUMENT")
                    for text in batch
                ]
            }
            data = self._request_json(
                "POST",
                url,
                headers=self._auth_headers(),
                json=payload,
            )
            vectors.extend(self._parse_embeddings(data, len(batch)))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        url = f"{self.base_url}/models/{self.model}:embedContent"
        payload = self._embedding_request(text, "RETRIEVAL_QUERY")
        data = self._request_json(
            "POST",
            url,
            headers=self._auth_headers(),
            json=payload,
        )
        vectors = self._parse_embeddings(data, 1)
        return vectors[0]
