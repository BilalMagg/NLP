"""Hugging Face Inference API embedding provider (optional).

Useful when a cloud BGE-M3 endpoint is available but running Ollama locally is
not.  The response shape differs between Inference API versions:

* a pooled vector:                 ``[0.1, 0.2, ...]``
* a batch of pooled vectors:       ``[[...], [...]]``
* token-level features:            ``[[[...], [...]], ...]``

Token-level responses are reduced with CLS pooling (the pooling used by
BGE-M3).  For a fully sovereign deployment prefer ``EMBEDDING_PROVIDER=ollama``.
"""

from __future__ import annotations

from typing import Any

import httpx

from embeddings.base import (
    EmbeddingConfigurationError,
    EmbeddingError,
    EmbeddingProvider,
)


class HuggingFaceEmbeddingProvider(EmbeddingProvider):
    name = "huggingface"

    def __init__(
        self,
        *,
        model: str,
        token: str | None = None,
        dimension: int | None = 1024,
        base_url: str = "https://api-inference.huggingface.co",
        timeout: float = 120.0,
        max_retries: int = 5,
        batch_size: int = 8,
        client: httpx.Client | None = None,
    ) -> None:
        if not token:
            raise EmbeddingConfigurationError(
                "HF_TOKEN is required when EMBEDDING_PROVIDER=huggingface"
            )
        super().__init__(
            model=model,
            dimension=dimension,
            timeout=timeout,
            max_retries=max_retries,
            client=client,
        )
        self.token = token
        self.base_url = base_url.rstrip("/")
        self.batch_size = batch_size

    def _endpoint(self) -> str:
        # Router style (2025+): https://router.huggingface.co/hf-inference/...
        if "router.huggingface.co" in self.base_url:
            return (
                f"{self.base_url}/hf-inference/models/{self.model}"
                "/pipeline/feature-extraction"
            )
        return f"{self.base_url}/models/{self.model}"

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------
    @staticmethod
    def _is_vector(value: Any) -> bool:
        return (
            isinstance(value, list)
            and bool(value)
            and all(isinstance(item, (int, float)) for item in value)
        )

    @classmethod
    def _pool(cls, value: Any) -> list[float]:
        """Reduce one item to a single dense vector (CLS pooling)."""

        if cls._is_vector(value):
            return [float(item) for item in value]
        if isinstance(value, list) and value:
            # Token-level features: use the first token ([CLS]).
            first = value[0]
            if cls._is_vector(first):
                return [float(item) for item in first]
            # Nested batch; recurse on the first sequence.
            return cls._pool(first)
        raise EmbeddingError("huggingface: cannot interpret embedding item")

    @classmethod
    def _parse(cls, data: Any, expected: int) -> list[list[float]]:
        if not isinstance(data, list):
            if isinstance(data, dict) and "error" in data:
                raise EmbeddingError(f"huggingface: {data['error']}")
            raise EmbeddingError("huggingface: unexpected response shape")

        # A single pooled vector returned for a one-item batch.
        if expected == 1 and cls._is_vector(data):
            vectors = [[float(item) for item in data]]
        else:
            vectors = [cls._pool(item) for item in data]

        return EmbeddingProvider._check_vectors(
            vectors, expected, provider="huggingface"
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
                json={
                    "inputs": batch,
                    "options": {"wait_for_model": True},
                },
            )
            vectors.extend(self._parse(data, len(batch)))
        return vectors
