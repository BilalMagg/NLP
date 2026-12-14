"""Embedding provider abstraction.

The ingestion pipeline only depends on this small interface, so switching from
Gemini (dev) to Ollama/bge-m3 (sovereign) is a configuration change, not a code
change.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any

import httpx


class EmbeddingError(RuntimeError):
    """Raised when an embedding provider fails or is misconfigured."""


class EmbeddingConfigurationError(EmbeddingError):
    """Raised for invalid provider configuration (missing key, bad mode, ...)."""


class EmbeddingProvider(ABC):
    name: str
    model: str
    dimension: int | None

    def __init__(
        self,
        *,
        model: str,
        dimension: int | None,
        timeout: float = 120.0,
        max_retries: int = 5,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.dimension = dimension
        self.max_retries = max_retries
        self._owns_client = client is None
        self.client = client or httpx.Client(timeout=timeout)

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> "EmbeddingProvider":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # HTTP helper with retry/backoff
    # ------------------------------------------------------------------
    def _request_json(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
    ) -> Any:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.request(
                    method,
                    url,
                    headers=headers,
                    params=params,
                    json=json,
                )
            except httpx.HTTPError as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(min(30.0, 1.5 * (2**attempt)))
                continue

            if response.status_code in {408, 409, 425, 429, 500, 502, 503, 504}:
                last_error = EmbeddingError(
                    f"{self.name}: HTTP {response.status_code} from {url}: "
                    f"{response.text[:400]}"
                )
                if attempt >= self.max_retries:
                    break
                retry_after = response.headers.get("Retry-After")
                try:
                    delay = float(retry_after) if retry_after else 1.5 * (2**attempt)
                except ValueError:
                    delay = 1.5 * (2**attempt)
                time.sleep(min(60.0, delay))
                continue

            if response.status_code >= 400:
                raise EmbeddingError(
                    f"{self.name}: HTTP {response.status_code} from {url}: "
                    f"{response.text[:500]}"
                )

            try:
                return response.json()
            except ValueError as exc:
                raise EmbeddingError(
                    f"{self.name}: invalid JSON response from {url}: "
                    f"{response.text[:500]}"
                ) from exc

        raise EmbeddingError(
            f"{self.name}: request failed after {self.max_retries + 1} attempts: "
            f"{last_error}"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of passages (document side)."""

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query.  Most providers can reuse the document path."""

        vectors = self.embed_documents([text])
        if not vectors:
            raise EmbeddingError(f"{self.name}: empty query embedding")
        return vectors[0]

    def health(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "model": self.model,
            "dimension": self.dimension,
            "status": "configured",
        }

    @staticmethod
    def _check_vectors(
        vectors: list[list[float]], expected: int, *, provider: str
    ) -> list[list[float]]:
        if len(vectors) != expected:
            raise EmbeddingError(
                f"{provider}: expected {expected} embeddings, got {len(vectors)}"
            )
        if not vectors:
            return vectors
        size = len(vectors[0])
        if size == 0:
            raise EmbeddingError(f"{provider}: provider returned an empty vector")
        for vector in vectors:
            if len(vector) != size:
                raise EmbeddingError(
                    f"{provider}: inconsistent vector sizes "
                    f"({size} vs {len(vector)})"
                )
        return vectors
