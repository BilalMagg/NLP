"""Qdrant collection management and hybrid (dense + sparse) retrieval.

The collection stores two named vectors per chunk:

* ``dense``  – semantic embedding produced by Gemini (dev) or bge-m3
  (sovereign),
* ``sparse`` – deterministic lexical vector computed in :mod:`sparse`.

Qdrant applies ``Modifier.IDF`` to the sparse vector, which yields a
BM25-like lexical score without a second ML model.  Dense and sparse results
are fused with Reciprocal Rank Fusion (RRF) server-side.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from qdrant_client import QdrantClient, models

from models import Chunk
from sparse import SparseEncoding, encode_document, encode_query

logger = logging.getLogger(__name__)

DENSE_VECTOR = "dense"
SPARSE_VECTOR = "sparse"

_PAYLOAD_INDEXES: tuple[tuple[str, Any], ...] = (
    ("doc_id", models.PayloadSchemaType.KEYWORD),
    ("organization", models.PayloadSchemaType.KEYWORD),
    ("language", models.PayloadSchemaType.KEYWORD),
    ("source_file", models.PayloadSchemaType.KEYWORD),
    ("section", models.PayloadSchemaType.KEYWORD),
    ("page", models.PayloadSchemaType.INTEGER),
    ("text", models.PayloadSchemaType.TEXT),
)


class QdrantStoreError(RuntimeError):
    """Raised for collection/dimension mismatches or Qdrant failures."""


class CollectionMismatchError(QdrantStoreError):
    """Raised when an existing collection does not match the configuration."""


@dataclass(slots=True)
class SearchHit:
    """One retrieval result with its citation payload."""

    id: str
    score: float
    payload: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return str(self.payload.get("text", ""))

    @property
    def citation(self) -> str:
        return str(self.payload.get("citation", ""))

    @property
    def section(self) -> str:
        return str(self.payload.get("section", ""))

    @property
    def page(self) -> int:
        return int(self.payload.get("page", 0) or 0)

    @property
    def language(self) -> str:
        return str(self.payload.get("language", ""))


# ---------------------------------------------------------------------------
# Client / collection
# ---------------------------------------------------------------------------
def create_client(
    url: str,
    *,
    api_key: str | None = None,
    timeout: float = 60.0,
) -> QdrantClient:
    """Create a Qdrant client.

    ``QDRANT_URL=:memory:`` builds an in-process Qdrant instance, which keeps
    the unit/integration tests independent from Docker.
    """

    if url in {":memory:", "memory", "local"}:
        return QdrantClient(location=":memory:")

    if url.startswith("localhost") or url.startswith("127.0.0.1"):
        url = f"http://{url}" if "://" not in url else url

    return QdrantClient(url=url, api_key=api_key, timeout=timeout)


def _dense_params(info: Any) -> dict[str, Any]:
    vectors = info.config.params.vectors
    if isinstance(vectors, dict):
        return vectors
    return {DENSE_VECTOR: vectors}


def _existing_dimension(info: Any) -> int | None:
    vectors = _dense_params(info)
    params = vectors.get(DENSE_VECTOR)
    if params is None:
        return None
    return int(params.size)


def _has_sparse(info: Any) -> bool:
    sparse = info.config.params.sparse_vectors
    return bool(sparse) and SPARSE_VECTOR in sparse


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    dimension: int,
    *,
    recreate: bool = False,
    distance: models.Distance = models.Distance.COSINE,
) -> bool:
    """Create the collection/indexes when needed.

    Returns ``True`` when a new collection was created.  Raises
    :class:`CollectionMismatchError` when the existing collection does not
    match the current embedding dimension or lacks the sparse vector; in that
    case run ``ingest --recreate``.
    """

    if dimension <= 0:
        raise QdrantStoreError("embedding dimension must be a positive integer")

    if recreate and client.collection_exists(collection_name):
        logger.warning("Deleting existing collection %s (--recreate)", collection_name)
        client.delete_collection(collection_name)

    created = False
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                DENSE_VECTOR: models.VectorParams(
                    size=dimension, distance=distance
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR: models.SparseVectorParams(
                    modifier=models.Modifier.IDF
                )
            },
        )
        created = True
        logger.info(
            "Created collection %s (dense=%d, sparse=IDF)",
            collection_name,
            dimension,
        )

    info = client.get_collection(collection_name)
    existing_dim = _existing_dimension(info)
    if existing_dim is not None and existing_dim != dimension:
        raise CollectionMismatchError(
            f"Collection {collection_name!r} stores {existing_dim}-dim dense "
            f"vectors but the configured provider produces {dimension}. "
            "Re-run ingestion with --recreate, or change EMBEDDING_DIM."
        )
    if existing_dim is None:
        raise CollectionMismatchError(
            f"Collection {collection_name!r} has no {DENSE_VECTOR!r} named "
            "vector. Re-run ingestion with --recreate."
        )
    if not _has_sparse(info):
        raise CollectionMismatchError(
            f"Collection {collection_name!r} has no {SPARSE_VECTOR!r} sparse "
            "vector. Re-run ingestion with --recreate."
        )

    for field_name, schema in _PAYLOAD_INDEXES:
        try:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=schema,
                wait=True,
            )
        except Exception as exc:  # index already exists or not supported
            logger.debug(
                "Payload index %s on %s not created: %s",
                field_name,
                collection_name,
                exc,
            )

    return created


# ---------------------------------------------------------------------------
# Writes
# ---------------------------------------------------------------------------
def _sparse_vector(encoding: SparseEncoding) -> models.SparseVector:
    return models.SparseVector(indices=encoding.indices, values=encoding.values)


def build_point(chunk: Chunk, dense_vector: Sequence[float]) -> models.PointStruct:
    return models.PointStruct(
        id=chunk.id,
        vector={
            DENSE_VECTOR: list(dense_vector),
            SPARSE_VECTOR: _sparse_vector(encode_document(chunk.embed_text)),
        },
        payload=chunk.payload,
    )


def upsert_chunks(
    client: QdrantClient,
    collection_name: str,
    chunks: Sequence[Chunk],
    dense_vectors: Sequence[Sequence[float]],
    *,
    batch_size: int = 64,
) -> int:
    if len(chunks) != len(dense_vectors):
        raise QdrantStoreError(
            f"chunks/vectors length mismatch ({len(chunks)} vs {len(dense_vectors)})"
        )

    points = [
        build_point(chunk, vector) for chunk, vector in zip(chunks, dense_vectors)
    ]
    for start in range(0, len(points), batch_size):
        client.upsert(
            collection_name=collection_name,
            points=points[start : start + batch_size],
            wait=True,
        )
    return len(points)


def delete_document(client: QdrantClient, collection_name: str, doc_id: str) -> None:
    client.delete(
        collection_name=collection_name,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_id", match=models.MatchValue(value=doc_id)
                    )
                ]
            )
        ),
        wait=True,
    )


# ---------------------------------------------------------------------------
# Filters / search
# ---------------------------------------------------------------------------
def build_filter(
    *,
    languages: Iterable[str] | None = None,
    doc_ids: Iterable[str] | None = None,
    organizations: Iterable[str] | None = None,
) -> models.Filter | None:
    must: list[Any] = []

    def condition(key: str, values: Iterable[str] | None) -> None:
        cleaned = sorted({value.strip() for value in values or [] if value.strip()})
        if not cleaned:
            return
        if len(cleaned) == 1:
            must.append(
                models.FieldCondition(
                    key=key, match=models.MatchValue(value=cleaned[0])
                )
            )
        else:
            must.append(
                models.FieldCondition(key=key, match=models.MatchAny(any=cleaned))
            )

    condition("language", languages)
    condition("doc_id", doc_ids)
    condition("organization", organizations)
    return models.Filter(must=must) if must else None


def _rrf_fuse(
    result_lists: Sequence[Sequence[models.ScoredPoint]],
    *,
    limit: int,
    rank_constant: int = 60,
) -> list[SearchHit]:
    """Client-side RRF used when the server has no Query API fusion."""

    scores: dict[str, float] = {}
    payloads: dict[str, dict[str, Any]] = {}
    for results in result_lists:
        for rank, point in enumerate(results, start=1):
            point_id = str(point.id)
            scores[point_id] = scores.get(point_id, 0.0) + 1.0 / (
                rank_constant + rank
            )
            if point.payload is not None:
                payloads[point_id] = dict(point.payload)
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:limit]
    return [
        SearchHit(id=point_id, score=score, payload=payloads.get(point_id, {}))
        for point_id, score in ranked
    ]


def search(
    client: QdrantClient,
    collection_name: str,
    *,
    dense_query: Sequence[float],
    query_text: str,
    limit: int = 8,
    prefetch_limit: int = 40,
    query_filter: models.Filter | None = None,
) -> list[SearchHit]:
    """Hybrid dense+sparse retrieval fused with RRF."""

    if limit <= 0:
        return []
    prefetch_limit = max(limit, prefetch_limit)

    sparse = encode_query(query_text)
    prefetch: list[models.Prefetch] = [
        models.Prefetch(
            query=list(dense_query),
            using=DENSE_VECTOR,
            limit=prefetch_limit,
            filter=query_filter,
        )
    ]
    if sparse:
        prefetch.append(
            models.Prefetch(
                query=_sparse_vector(sparse),
                using=SPARSE_VECTOR,
                limit=prefetch_limit,
                filter=query_filter,
            )
        )

    try:
        response = client.query_points(
            collection_name=collection_name,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        points = response.points if hasattr(response, "points") else response
        return [
            SearchHit(
                id=str(point.id),
                score=float(point.score),
                payload=dict(point.payload or {}),
            )
            for point in points
        ]
    except Exception as exc:  # older Qdrant server without Query API fusion
        logger.warning(
            "Server-side RRF failed (%s); falling back to client-side fusion", exc
        )
        result_lists: list[Sequence[models.ScoredPoint]] = []
        dense_response = client.query_points(
            collection_name=collection_name,
            query=list(dense_query),
            using=DENSE_VECTOR,
            query_filter=query_filter,
            limit=prefetch_limit,
            with_payload=True,
        )
        result_lists.append(
            dense_response.points
            if hasattr(dense_response, "points")
            else dense_response
        )
        if sparse:
            sparse_response = client.query_points(
                collection_name=collection_name,
                query=_sparse_vector(sparse),
                using=SPARSE_VECTOR,
                query_filter=query_filter,
                limit=prefetch_limit,
                with_payload=True,
            )
            result_lists.append(
                sparse_response.points
                if hasattr(sparse_response, "points")
                else sparse_response
            )
        return _rrf_fuse(result_lists, limit=limit)


# ---------------------------------------------------------------------------
# Introspection
# ---------------------------------------------------------------------------
def count_points(client: QdrantClient, collection_name: str) -> int:
    try:
        return int(client.count(collection_name, exact=True).count)
    except Exception as exc:
        raise QdrantStoreError(
            f"Cannot count points in {collection_name!r}: {exc}"
        ) from exc


def collection_summary(client: QdrantClient, collection_name: str) -> dict[str, Any]:
    if not client.collection_exists(collection_name):
        return {"exists": False, "name": collection_name}
    info = client.get_collection(collection_name)
    return {
        "exists": True,
        "name": collection_name,
        "points": count_points(client, collection_name),
        "dense_dimension": _existing_dimension(info),
        "sparse": _has_sparse(info),
        "status": str(info.status),
    }


def list_doc_ids(client: QdrantClient, collection_name: str) -> list[str]:
    """Return the distinct ``doc_id`` values stored in the collection."""

    doc_ids: set[str] = set()
    offset: Any = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=256,
            offset=offset,
            with_payload=["doc_id"],
            with_vectors=False,
        )
        for point in points:
            if point.payload and point.payload.get("doc_id"):
                doc_ids.add(str(point.payload["doc_id"]))
        if offset is None:
            break
    return sorted(doc_ids)
