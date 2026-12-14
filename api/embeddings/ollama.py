"""Local Ollama embedding provider (sovereign mode).

The target production stack uses ``bge-m3`` through Ollama, so no document ever
leaves the machine.  Ollama's newer ``/api/embed`` endpoint accepts a batch of
inputs; the legacy ``/api/embeddings`` endpoint is used as a fallback for older
Ollama versions.
"""

from __future__ import annotations

from typing import Any

import httpx

from embeddings.base import (
    EmbeddingConfigurationError,
    EmbeddingError,
    EmbeddingProvider,
)


class OllamaEmbeddingProvider(EmbeddingProvider):
    name = "ollama"

    def __init__(
        self,
        *,
        model: str,
        dimension: int | None = 1024,
        base_url: str = "http://localhost:11434",
        timeout: float = 120.0,
        max_retries: int = 5,
        batch_size: int = 16,
        client: httpx.Client | None = None,
    ) -> None:
        if not base_url:
            raise EmbeddingConfigurationError(
                "OLLAMA_URL is required when EMBEDDING_PROVIDER=ollama"
            )
        super().__init__(
            model=model,
            dimension=dimension,
            timeout=timeout,
            max_retries=max_retries,
            client=client,
        )
        self.base_url = base_url.rstrip("/")
        self.batch_size = batch_size

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_batch(data: Any, expected: int) -> list[list[float]]:
        if not isinstance(data, dict):
            raise EmbeddingError("ollama: unexpected response shape")
        embeddings = data.get("embeddings")
        if embeddings is None and "embedding" in data:
            embeddings = [data["embedding"]]
        if not isinstance(embeddings, list):
            raise EmbeddingError("ollama: response does not contain embeddings")

        vectors: list[list[float]] = []
        for item in embeddings:
            if not isinstance(item, list):
                raise EmbeddingError("ollama: malformed embedding item")
            vectors.append([float(value) for value in item])
        return EmbeddingProvider._check_vectors(vectors, expected, provider="ollama")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            data = self._embed_batch(batch)
            vectors.extend(self._parse_batch(data, len(batch)))
        return vectors

    def _embed_batch(self, batch: list[str]) -> Any:
        url = f"{self.base_url}/api/embed"
        try:
            return self._request_json(
                "POST",
                url,
                json={
                    "model": self.model,
                    "input": batch,
                    "truncate": True,
                },
            )
        except EmbeddingError as exc:
            # Older Ollama versions only expose /api/embeddings (single input).
            if "HTTP 404" not in str(exc):
                raise
            data = self._request_json(
                "POST",
                f"{self.base_url}/api/embeddings",
                json={"model": self.model, "prompt": batch[0]},
            )
            first = self._parse_batch(data, 1)
            if len(batch) == 1:
                return {"embeddings": first}
            # The legacy endpoint cannot batch: embed the remaining items.
            vectors = first
            for text in batch[1:]:
                vectors.extend(
                    self._parse_batch(
                        self._request_json(
                            "POST",
                            f"{self.base_url}/api/embeddings",
                            json={"model": self.model, "prompt": text},
                        ),
                        1,
                    )
                )
            return {"embeddings": vectors}

    def health(self) -> dict[str, Any]:
        info = super().health()
        try:
            # Short, single-shot probe: do not retry a health check for a
            # minute when Ollama is simply not running.
            response = self.client.get(
                f"{self.base_url}/api/tags", timeout=5.0
            )
            response.raise_for_status()
            data = response.json()
            models = {
                str(item.get("name", "")).split(":")[0]
                for item in data.get("models", [])
                if isinstance(item, dict)
            }
            info["reachable"] = True
            info["model_available"] = self.model.split(":")[0] in models
        except Exception as exc:
            info["reachable"] = False
            info["error"] = str(exc)
        return info
