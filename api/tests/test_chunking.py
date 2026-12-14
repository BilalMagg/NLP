"""Tests for section-aware chunking and citations."""

from __future__ import annotations

from models import ExtractionResult, ManifestDocument, TextBlock
from chunking import chunk_document


def _document(**overrides: object) -> ManifestDocument:
    values = {
        "file": "guide.pdf",
        "doc_id": "guide",
        "title": "Guide de premiers secours",
        "organization": "Croix-Rouge",
        "language": "fr",
        "url": "https://example.org/guide.pdf",
    }
    values.update(overrides)
    return ManifestDocument(**values)


def _extraction() -> ExtractionResult:
    return ExtractionResult(
        page_count=2,
        blocks=[
            TextBlock(text="1. Hémorragie externe", page=1, is_heading=True, heading_level=1),
            TextBlock(
                text=(
                    "Une hémorragie externe est une perte de sang visible. "
                    "Il faut comprimer la plaie avec un pansement stérile et "
                    "allonger la victime. "
                )
                * 4,
                page=1,
            ),
            TextBlock(
                text=(
                    "Si le saignement persiste, ajouter un deuxième pansement "
                    "et appeler les secours. Surveiller la conscience et la "
                    "respiration de la victime. "
                )
                * 3,
                page=2,
            ),
            TextBlock(text="2. Brûlures", page=2, is_heading=True, heading_level=1),
            TextBlock(
                text=(
                    "Refroidir la brûlure sous de l'eau tempérée pendant vingt "
                    "minutes. Retirer les vêtements non collés et couvrir la "
                    "zone avec un linge propre. "
                )
                * 3,
                page=2,
            ),
        ],
    )


def test_chunks_keep_section_page_and_citation_metadata() -> None:
    document = _document()
    result = chunk_document(
        _extraction(), document, chunk_size=320, overlap=60, min_chunk_size=40
    )

    assert result.chunks
    assert result.document is document
    assert result.page_count == 2

    for chunk in result.chunks:
        assert chunk.doc_id == "guide"
        assert chunk.source_file == "guide.pdf"
        assert chunk.section in {"1. Hémorragie externe", "2. Brûlures"}
        assert 1 <= chunk.page <= chunk.page_end <= 2
        assert document.title in chunk.citation
        assert f"p. {chunk.page}" in chunk.citation
        assert chunk.char_count == len(chunk.text)
        assert document.organization in chunk.embed_text
        assert document.title in chunk.embed_text
        assert chunk.text in chunk.embed_text


def test_chunks_respect_size_bounds_including_overlap() -> None:
    result = chunk_document(
        _extraction(), _document(), chunk_size=300, overlap=50, min_chunk_size=40
    )
    assert result.chunks
    for chunk in result.chunks:
        # The overlap carry is added before a new piece, so a chunk may exceed
        # the target by at most the overlap.
        assert chunk.char_count <= 300 + 50 + 5


def test_chunk_ids_are_deterministic_and_unique() -> None:
    first = chunk_document(
        _extraction(), _document(), chunk_size=300, overlap=50, min_chunk_size=40
    )
    second = chunk_document(
        _extraction(), _document(), chunk_size=300, overlap=50, min_chunk_size=40
    )
    first_ids = [chunk.id for chunk in first.chunks]
    second_ids = [chunk.id for chunk in second.chunks]
    assert first_ids == second_ids
    assert len(first_ids) == len(set(first_ids))


def test_chunk_ids_change_when_text_changes() -> None:
    extraction = _extraction()
    extraction.blocks[1] = TextBlock(text="Texte totalement différent.", page=1)
    first = chunk_document(_extraction(), _document(), chunk_size=300, overlap=0)
    second = chunk_document(extraction, _document(), chunk_size=300, overlap=0)
    assert {chunk.id for chunk in first.chunks} != {
        chunk.id for chunk in second.chunks
    }


def test_tiny_final_fragment_is_merged() -> None:
    extraction = ExtractionResult(
        page_count=1,
        blocks=[
            TextBlock(text="Section", page=1, is_heading=True),
            TextBlock(text="A" * 300, page=1),
        ],
    )
    result = chunk_document(
        extraction, _document(), chunk_size=260, overlap=0, min_chunk_size=80
    )
    assert len(result.chunks) == 1
    assert 300 <= result.chunks[0].char_count <= 305
    assert result.chunks[0].text.startswith("A" * 100)


def test_empty_extraction_produces_no_chunks() -> None:
    result = chunk_document(
        ExtractionResult(page_count=0, blocks=[]), _document()
    )
    assert result.chunks == []
    assert result.char_total == 0
