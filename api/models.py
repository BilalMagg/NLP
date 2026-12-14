"""Pydantic models shared by extraction, chunking, ingestion and search."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------
class ManifestDocument(BaseModel):
    """A validated protocol document described in ``manifest.json``."""

    file: str = Field(description="PDF filename, relative to the manifest folder")
    doc_id: str = Field(description="Stable, URL-safe identifier")
    title: str
    organization: str
    language: str = Field(default="fr", description="ISO 639-1 code, e.g. fr/en/ar")
    published_year: int | None = None
    url: str | None = None
    license: str | None = None
    sha256: str | None = None
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    notes: str | None = None

    @field_validator("file")
    @classmethod
    def _pdf_file(cls, value: str) -> str:
        value = value.strip()
        if not value.lower().endswith(".pdf"):
            raise ValueError("manifest files must be PDFs")
        if Path(value).name != value:
            raise ValueError("manifest 'file' must be a filename, not a path")
        return value

    @field_validator("doc_id")
    @classmethod
    def _slug(cls, value: str) -> str:
        value = value.strip().lower()
        allowed = set("abcdefghijklmnopqrstuvwxyz0123456789._-")
        if not value or any(ch not in allowed for ch in value):
            raise ValueError(
                "doc_id must contain only lowercase letters, digits, '.', '_' or '-'"
            )
        return value

    @field_validator("language")
    @classmethod
    def _language(cls, value: str) -> str:
        value = value.strip().lower()
        if len(value) < 2:
            raise ValueError("language must be an ISO 639-1 code")
        return value

    @model_validator(mode="after")
    def _page_range(self) -> "ManifestDocument":
        if (
            self.page_start is not None
            and self.page_end is not None
            and self.page_start > self.page_end
        ):
            raise ValueError("page_start must be <= page_end")
        return self

    def path(self, manifest_dir: Path) -> Path:
        return manifest_dir / self.file


class Manifest(BaseModel):
    version: int = 1
    documents: list[ManifestDocument]

    @model_validator(mode="after")
    def _unique(self) -> "Manifest":
        files = [doc.file for doc in self.documents]
        doc_ids = [doc.doc_id for doc in self.documents]
        if len(files) != len(set(files)):
            raise ValueError("duplicate 'file' entries in manifest")
        if len(doc_ids) != len(set(doc_ids)):
            raise ValueError("duplicate 'doc_id' entries in manifest")
        return self


# ---------------------------------------------------------------------------
# PDF extraction
# ---------------------------------------------------------------------------
class TextBlock(BaseModel):
    """A paragraph or heading extracted from a PDF page."""

    text: str
    page: int = Field(ge=1)
    is_heading: bool = False
    heading_level: int = 0
    font_size: float = 0.0
    bold: bool = False


class ExtractionResult(BaseModel):
    page_count: int
    blocks: list[TextBlock]
    empty_pages: list[int] = Field(default_factory=list)
    garbled_pages: list[int] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @property
    def heading_count(self) -> int:
        return sum(1 for block in self.blocks if block.is_heading)


# ---------------------------------------------------------------------------
# Chunks
# ---------------------------------------------------------------------------
class Chunk(BaseModel):
    """A retrievable unit ready to be embedded and stored in Qdrant."""

    id: str
    doc_id: str
    chunk_index: int
    text: str
    embed_text: str
    title: str
    organization: str
    language: str
    source_file: str
    section: str
    page: int
    page_end: int
    char_count: int
    citation: str
    url: str | None = None

    @property
    def payload(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "chunk_id": self.id,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "title": self.title,
            "organization": self.organization,
            "language": self.language,
            "source_file": self.source_file,
            "section": self.section,
            "page": self.page,
            "page_end": self.page_end,
            "char_count": self.char_count,
            "citation": self.citation,
            "url": self.url,
        }


class DocumentChunks(BaseModel):
    document: ManifestDocument
    chunks: list[Chunk]
    page_count: int
    empty_pages: list[int] = Field(default_factory=list)
    garbled_pages: list[int] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @property
    def char_total(self) -> int:
        return sum(chunk.char_count for chunk in self.chunks)


class IngestionSummary(BaseModel):
    documents: int = 0
    pages: int = 0
    chunks: int = 0
    embedded_chunks: int = 0
    garbled_pages: int = 0
    skipped_documents: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()
