"""Integration tests for the in-memory Qdrant store."""

from __future__ import annotations

import uuid

import pytest
from qdrant_client import models

from models import Chunk
from qdrant_store import (
    CollectionMismatchError,
    build_filter,
    collection_summary,
    count_points,
    create_client,
    delete_document,
    ensure_collection,
    search,
    upsert_chunks,
)


def _chunk(
    *,
    doc_id: str = "doc",
    index: int = 0,
    text: str = "Une hémorragie externe se comprime.",
    language: str = "fr",
    section: str = "Hémorragie",
) -> Chunk:
    chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{index}"))
    return Chunk(
        id=chunk_id,
        doc_id=doc_id,
        chunk_index=index,
        text=text,
        embed_text=f"Organisation — Titre — {section}\n{text}",
        title="Titre",
        organization="Organisation",
        language=language,
        source_file=f"{doc_id}.pdf",
        section=section,
        page=1,
        page_end=1,
        char_count=len(text),
        citation=f"Titre — {section}, p. 1",
        url="https://example.org/doc.pdf",
    )


@pytest.fixture()
def client():
    client = create_client(":memory:")
    yield client
    client.close()


def test_ensure_collection_creates_dense_and_sparse_vectors(client) -> None:
    created = ensure_collection(client, "protocoles", 4)
    assert created is True
    summary = collection_summary(client, "protocoles")
    assert summary["exists"] is True
    assert summary["points"] == 0
    assert summary["dense_dimension"] == 4
    assert summary["sparse"] is True
    assert summary["status"].lower().endswith("green")
    assert ensure_collection(client, "protocoles", 4) is False


def test_dimension_mismatch_requires_recreate(client) -> None:
    ensure_collection(client, "protocoles", 4)
    with pytest.raises(CollectionMismatchError, match="stores 4-dim"):
        ensure_collection(client, "protocoles", 8)

    assert ensure_collection(client, "protocoles", 8, recreate=True) is True


def test_upsert_search_and_delete(client) -> None:
    ensure_collection(client, "protocoles", 4)
    chunks = [
        _chunk(index=0, text="Une hémorragie externe se comprime."),
        _chunk(index=1, text="Une brûlure se refroidit sous l'eau.", section="Brûlure"),
        _chunk(index=2, doc_id="other", text="Un arrêt cardiaque nécessite une RCP.", language="fr"),
    ]
    vectors = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
    assert upsert_chunks(client, "protocoles", chunks, vectors) == 3
    assert count_points(client, "protocoles") == 3

    hits = search(
        client,
        "protocoles",
        dense_query=[1.0, 0.0, 0.0, 0.0],
        query_text="hémorragie",
        limit=3,
    )
    assert hits
    assert hits[0].payload["doc_id"] == "doc"
    assert "hémorragie" in hits[0].text.lower()
    assert hits[0].citation.startswith("Titre — Hémorragie")
    assert all(hit.score > 0 for hit in hits)

    filtered = search(
        client,
        "protocoles",
        dense_query=[1.0, 0.0, 0.0, 0.0],
        query_text="hémorragie",
        limit=5,
        query_filter=build_filter(doc_ids=["other"]),
    )
    assert [hit.payload["doc_id"] for hit in filtered] == ["other"]

    empty = search(
        client,
        "protocoles",
        dense_query=[1.0, 0.0, 0.0, 0.0],
        query_text="hémorragie",
        limit=5,
        query_filter=build_filter(languages=["ar"]),
    )
    assert empty == []

    delete_document(client, "protocoles", "doc")
    assert count_points(client, "protocoles") == 1


def test_search_limit_zero_returns_empty(client) -> None:
    ensure_collection(client, "protocoles", 4)
    assert (
        search(
            client,
            "protocoles",
            dense_query=[1.0, 0.0, 0.0, 0.0],
            query_text="x",
            limit=0,
        )
        == []
    )


def test_build_filter_combines_conditions() -> None:
    assert build_filter() is None
    query_filter = build_filter(
        languages=["fr", "ar"], doc_ids=["doc"], organizations=["IFRC"]
    )
    assert isinstance(query_filter, models.Filter)
    assert len(query_filter.must) == 3
    assert query_filter.must[0].match.any == ["ar", "fr"]
    assert query_filter.must[1].match.value == "doc"
