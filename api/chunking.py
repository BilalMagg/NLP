"""Section-aware, overlapping chunking with deterministic IDs."""

from __future__ import annotations

import hashlib
import re
import uuid

from models import Chunk, DocumentChunks, ExtractionResult, ManifestDocument, TextBlock

_SENTENCE_RE = re.compile(r"(?<=[.!?؟۔])\s+")
_WHITESPACE_RE = re.compile(r"\s+")


def _split_long_text(text: str, max_len: int) -> list[str]:
    """Split ``text`` into <= ``max_len`` pieces without cutting words."""

    if len(text) <= max_len:
        return [text]

    pieces: list[str] = []
    paragraphs = text.split("\n\n")
    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= max_len:
            pieces.append(paragraph)
            continue

        sentences = _SENTENCE_RE.split(paragraph)
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(sentence) <= max_len:
                pieces.append(sentence)
                continue

            # A single sentence is still too long: fall back to words.
            current: list[str] = []
            current_len = 0
            for word in sentence.split():
                if len(word) > max_len:
                    if current:
                        pieces.append(" ".join(current))
                        current, current_len = [], 0
                    pieces.extend(
                        word[i : i + max_len] for i in range(0, len(word), max_len)
                    )
                    continue
                extra = len(word) + (1 if current else 0)
                if current_len + extra > max_len and current:
                    pieces.append(" ".join(current))
                    current, current_len = [], 0
                current.append(word)
                current_len += extra
            if current:
                pieces.append(" ".join(current))
    return pieces


def _overlap_tail(text: str, overlap: int) -> str:
    if overlap <= 0 or len(text) <= overlap:
        return ""
    tail = text[-overlap:]
    # Prefer a clean sentence/line start inside the tail.
    for separator in (". ", "! ", "? ", "؟ ", "۔ ", "\n"):
        index = tail.find(separator)
        if index != -1 and index < len(tail) - 20:
            tail = tail[index + len(separator) :]
            break
    else:
        # Otherwise start at a word boundary.
        match = re.search(r"\s", tail)
        if match and match.start() < len(tail) - 20:
            tail = tail[match.start() + 1 :]
    return tail.strip()


def _citation(document: ManifestDocument, section: str, page: int, page_end: int) -> str:
    page_label = f"p. {page}" if page == page_end else f"p. {page}-{page_end}"
    if section and section.lower() not in {"document", "général", "general"}:
        return f"{document.title} — {section}, {page_label}"
    return f"{document.title}, {page_label}"


def _make_chunk(
    *,
    document: ManifestDocument,
    text: str,
    section: str,
    page: int,
    page_end: int,
    chunk_index: int,
) -> Chunk:
    text = _WHITESPACE_RE.sub(" ", text).strip() if "\n" not in text else text.strip()
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
    chunk_id = str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"{document.doc_id}:{page}:{chunk_index}:{digest}",
        )
    )
    embed_header = f"{document.organization} — {document.title} — {section}\n"
    return Chunk(
        id=chunk_id,
        doc_id=document.doc_id,
        chunk_index=chunk_index,
        text=text,
        embed_text=f"{embed_header}{text}",
        title=document.title,
        organization=document.organization,
        language=document.language,
        source_file=document.file,
        section=section,
        page=page,
        page_end=page_end,
        char_count=len(text),
        citation=_citation(document, section, page, page_end),
        url=document.url,
    )


def chunk_document(
    extraction: ExtractionResult,
    document: ManifestDocument,
    *,
    chunk_size: int = 1200,
    overlap: int = 200,
    min_chunk_size: int = 120,
) -> DocumentChunks:
    """Turn extracted blocks into overlapping, source-traceable chunks."""

    chunks: list[Chunk] = []
    buffer: list[tuple[str, int]] = []
    carry_text = ""
    carry_page: int | None = None
    section = "Document"
    chunk_index = 0

    def buffer_len() -> int:
        return sum(len(text) for text, _ in buffer) + len(carry_text)

    def flush(*, final: bool = False) -> None:
        nonlocal buffer, carry_text, carry_page, chunk_index

        if not buffer:
            if final:
                carry_text = ""
                carry_page = None
            return

        parts: list[tuple[str, int]] = []
        if carry_text:
            parts.append((carry_text, carry_page or buffer[0][1]))
        parts.extend(buffer)

        text = "\n\n".join(part for part, _ in parts).strip()
        if not text:
            buffer = []
            carry_text = ""
            carry_page = None
            return

        if final and len(text) < min_chunk_size and chunks and chunks[-1].section == section:
            # Merge a tiny final fragment into the previous chunk instead of
            # creating a low-value embedding.
            previous = chunks[-1]
            merged_text = f"{previous.text}\n\n{text}".strip()
            chunks[-1] = _make_chunk(
                document=document,
                text=merged_text,
                section=previous.section,
                page=previous.page,
                page_end=max(previous.page_end, parts[-1][1]),
                chunk_index=previous.chunk_index,
            )
            buffer = []
            carry_text = ""
            carry_page = None
            return

        page_start = parts[0][1]
        page_end = parts[-1][1]
        chunks.append(
            _make_chunk(
                document=document,
                text=text,
                section=section,
                page=page_start,
                page_end=page_end,
                chunk_index=chunk_index,
            )
        )
        chunk_index += 1

        if final:
            carry_text = ""
            carry_page = None
        else:
            carry_text = _overlap_tail(text, overlap)
            carry_page = page_end if carry_text else None
        buffer = []

    for block in extraction.blocks:
        if block.is_heading:
            flush()
            section = (block.text.strip() or "Document")[:150]
            carry_text = ""
            carry_page = None
            continue

        text = block.text.strip()
        if not text:
            continue

        # A block larger than the target size must be split before appending.
        if buffer_len() + len(text) > chunk_size and buffer:
            flush()

        pieces = _split_long_text(text, chunk_size)
        for piece in pieces:
            if buffer and buffer_len() + len(piece) > chunk_size:
                flush()
            buffer.append((piece, block.page))
            if buffer_len() >= chunk_size:
                flush()

    flush(final=True)

    return DocumentChunks(
        document=document,
        chunks=chunks,
        page_count=extraction.page_count,
        empty_pages=extraction.empty_pages,
        garbled_pages=extraction.garbled_pages,
        warnings=extraction.warnings,
    )
