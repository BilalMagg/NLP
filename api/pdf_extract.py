"""PDF text extraction with page/section metadata.

The extraction is deliberately conservative:

* running headers/footers and page numbers are removed,
* table-of-contents pages are skipped,
* headings are detected from font size, weight, numbering and casing,
* text is normalised with NFKC (important for Arabic presentation forms),
* every block keeps the PDF page number used in the final citation.

Scanned PDFs are reported through ``warnings``/``empty_pages`` instead of being
silently indexed as empty content.  OCR is intentionally out of Sprint 1 scope.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from models import ExtractionResult, ManifestDocument, TextBlock


class PdfExtractionError(RuntimeError):
    """Raised when a PDF cannot be opened or is encrypted."""


# ---------------------------------------------------------------------------
# Internal representation
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class _Line:
    text: str
    page: int
    bbox: tuple[float, float, float, float]
    size: float
    bold: bool
    block_no: int
    line_no: int


@dataclass(slots=True)
class _Page:
    number: int
    width: float
    height: float
    lines: list[_Line] = field(default_factory=list)
    image_count: int = 0
    is_toc: bool = False


_PAGE_NUMBER_RE = re.compile(
    r"^\s*(?:page\s*)?[-–—]?\s*\d{1,4}\s*(?:/\s*\d{1,4})?\s*[-–—]?\s*$",
    re.IGNORECASE,
)
_DOT_LEADER_RE = re.compile(r"\.{3,}\s*\d+\s*$")
_NUMBERED_HEADING_RE = re.compile(r"^\s*(\d+(?:\.\d+)*)[\.\)]?\s+\S")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-•*–—▪◦]|\d+[.)])\s+")
_BULLET_ONLY_RE = re.compile(r"^[\s\-•*–—▪◦]+$")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_MULTISPACE_RE = re.compile(r"[ \t\u00a0]+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?%])")
_HYPHEN_BREAK_RE = re.compile(r"(\w)-\n(\w)")
_WORD_CHAR_RE = re.compile(r"[^\W_]", re.UNICODE)


def _looks_garbled_arabic(text: str) -> bool:
    """Detect Arabic pages whose embedded font mapping is broken.

    Some PDFs use subset fonts without a usable ``ToUnicode`` table.  PyMuPDF
    then returns a mix of Arabic presentation forms and arbitrary Latin glyphs,
    e.g. ``"! ر د"``.  Such pages cannot be indexed reliably and need OCR.
    """

    text = unicodedata.normalize("NFKC", text)
    tokens = [token for token in text.split() if _WORD_CHAR_RE.search(token)]
    if len(tokens) < 15:
        return False

    single_ratio = sum(
        1 for token in tokens if len(_WORD_CHAR_RE.findall(token)) <= 1
    ) / len(tokens)
    mean_chars = sum(
        len(_WORD_CHAR_RE.findall(token)) for token in tokens
    ) / len(tokens)
    arabic = sum(1 for char in text if "\u0600" <= char <= "\u06ff")
    latin = sum(1 for char in text if char.isascii() and char.isalpha())
    total_letters = arabic + latin
    latin_ratio = latin / total_letters if total_letters else 0.0

    if single_ratio > 0.40 or mean_chars < 2.5:
        return True
    return latin_ratio > 0.25 and single_ratio > 0.30


def _clean_text(text: str) -> str:
    """Normalise extracted text while preserving paragraph/list breaks."""

    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00ad", "")  # soft hyphen
    text = _CONTROL_RE.sub(" ", text)
    text = _MULTISPACE_RE.sub(" ", text)
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _normalise_repeated(text: str) -> str:
    """Normalise a line for running-header/footer frequency comparison."""

    text = unicodedata.normalize("NFKC", text).casefold()
    text = _MULTISPACE_RE.sub(" ", text).strip()
    text = re.sub(r"\d+", "#", text)
    return text


def _join_spans(spans: list[dict]) -> str:
    parts: list[str] = []
    for span in spans:
        piece = span.get("text", "")
        if not piece:
            continue
        if parts and not parts[-1].endswith((" ", "\n")) and not piece.startswith(
            (" ", "\n", ".", ",", ";", ":", ")", "]", "!", "?")
        ):
            parts.append(" ")
        parts.append(piece)
    return "".join(parts)


def _extract_lines(page: pymupdf.Page, page_number: int) -> list[_Line]:
    data = page.get_text("dict", sort=False)
    lines: list[_Line] = []
    for block_no, block in enumerate(data.get("blocks", [])):
        if block.get("type") != 0:  # 0 = text block, 1 = image
            continue
        for line_no, line in enumerate(block.get("lines", [])):
            spans = [span for span in line.get("spans", []) if span.get("text")]
            if not spans:
                continue
            text = _join_spans(spans)
            if not text.strip() or _BULLET_ONLY_RE.match(text):
                continue
            size = max(float(span.get("size", 0.0)) for span in spans)
            bold = any(bool(int(span.get("flags", 0)) & 16) for span in spans)
            bbox_raw = line.get("bbox") or block.get("bbox") or (0, 0, 0, 0)
            bbox = tuple(float(value) for value in bbox_raw)
            lines.append(
                _Line(
                    text=text.strip(),
                    page=page_number,
                    bbox=bbox,  # type: ignore[arg-type]
                    size=size,
                    bold=bold,
                    block_no=block_no,
                    line_no=line_no,
                )
            )
    return lines


def _is_toc_page(lines: list[_Line]) -> bool:
    if len(lines) < 5:
        return False
    dot_leaders = sum(1 for line in lines if _DOT_LEADER_RE.search(line.text))
    return dot_leaders >= max(3, int(len(lines) * 0.2))


def _repeated_header_footer_keys(
    pages: list[_Page],
    body_size: float,
) -> tuple[set[str], set[str]]:
    """Return normalised keys that repeat in the top/bottom zones of many pages.

    Lines that are larger than the body text (titles/headings) and numbered
    headings are ignored: a section heading such as ``1. Introduction`` must
    not be mistaken for a running header just because the number changes.
    """

    top: Counter[str] = Counter()
    bottom: Counter[str] = Counter()

    def eligible(line: _Line) -> bool:
        if line.size > body_size + 1.5:
            return False
        if _NUMBERED_HEADING_RE.match(line.text):
            return False
        if _PAGE_NUMBER_RE.match(line.text):
            return False
        return True

    for page in pages:
        if page.is_toc or not page.lines:
            continue
        for line in page.lines[:2]:
            if eligible(line):
                top[_normalise_repeated(line.text)] += 1
        for line in page.lines[-2:]:
            if eligible(line):
                bottom[_normalise_repeated(line.text)] += 1

    threshold = max(3, int(len(pages) * 0.35))
    repeated_top = {
        key for key, count in top.items() if key and count >= threshold and len(key) <= 140
    }
    repeated_bottom = {
        key
        for key, count in bottom.items()
        if key and count >= threshold and len(key) <= 140
    }
    return repeated_top, repeated_bottom


def _is_running_header_footer(
    line: _Line,
    page: _Page,
    repeated_top: set[str],
    repeated_bottom: set[str],
) -> bool:
    y0, y1 = line.bbox[1], line.bbox[3]
    in_top_zone = y1 <= page.height * 0.12
    in_bottom_zone = y0 >= page.height * 0.88
    if not (in_top_zone or in_bottom_zone):
        return False

    key = _normalise_repeated(line.text)
    if in_top_zone and key in repeated_top:
        return True
    if in_bottom_zone and key in repeated_bottom:
        return True
    if _PAGE_NUMBER_RE.match(line.text):
        return True
    return False


def _body_font_size(pages: list[_Page]) -> float:
    weights: Counter[float] = Counter()
    for page in pages:
        if page.is_toc:
            continue
        for line in page.lines:
            if line.text.strip():
                weights[round(line.size, 1)] += len(line.text)
    if not weights:
        return 10.0
    return weights.most_common(1)[0][0]


def _join_block_lines(lines: list[_Line]) -> str:
    parts: list[str] = []
    for index, line in enumerate(lines):
        text = line.text.strip()
        if not text:
            continue
        if index == 0:
            parts.append(text)
            continue
        previous = parts[-1]
        if previous.endswith("-") and text[:1].islower():
            # De-hyphenate a word broken across two lines.
            parts[-1] = previous[:-1] + text
            continue
        if _LIST_ITEM_RE.match(text):
            parts.append("\n" + text)
        else:
            parts.append(" " + text)
    return _clean_text("".join(parts))


def _heading_level(text: str, max_size: float, body_size: float) -> int:
    numbered = _NUMBERED_HEADING_RE.match(text)
    if numbered:
        depth = len(numbered.group(1).split("."))
        return max(1, min(3, depth))
    if max_size >= body_size + 5:
        return 1
    if max_size >= body_size + 2.5:
        return 2
    return 3


def _is_heading(
    text: str,
    *,
    max_size: float,
    bold_ratio: float,
    body_size: float,
) -> bool:
    word_count = len(text.split())
    text_len = len(text)
    if not word_count or text_len > 180 or _BULLET_ONLY_RE.match(text):
        return False
    if _LIST_ITEM_RE.match(text) and text_len > 70 and max_size < body_size + 2:
        return False

    uppercase_chars = sum(1 for ch in text if ch.isupper())
    alphabetic_chars = sum(1 for ch in text if ch.isalpha())
    uppercase_ratio = uppercase_chars / alphabetic_chars if alphabetic_chars else 0.0
    numbered = bool(_NUMBERED_HEADING_RE.match(text))
    periods = text.count(".")

    score = 0
    if max_size >= body_size + 2.0:
        score += 2
    elif max_size >= body_size + 1.0:
        score += 1
    if bold_ratio >= 0.6:
        score += 1
    if numbered and text_len <= 120:
        score += 1
    if uppercase_ratio >= 0.8 and word_count <= 12:
        score += 1
    if text_len <= 100:
        score += 1
    if text_len > 160:
        score -= 1
    if word_count > 20:
        score -= 2
    if periods > 2:
        score -= 1
    if text.endswith((",", ";", ":")):
        score -= 1

    if numbered and max_size >= body_size + 2:
        return True
    return score >= 3


def _page_blocks(
    page: _Page,
    repeated_top: set[str],
    repeated_bottom: set[str],
    body_size: float,
) -> list[TextBlock]:
    by_block: dict[int, list[_Line]] = {}
    for line in page.lines:
        if _is_running_header_footer(line, page, repeated_top, repeated_bottom):
            continue
        by_block.setdefault(line.block_no, []).append(line)

    blocks: list[TextBlock] = []
    for block_no in sorted(by_block):
        lines = by_block[block_no]
        text = _join_block_lines(lines)
        if not text:
            continue
        max_size = max(line.size for line in lines)
        bold_ratio = sum(1 for line in lines if line.bold) / len(lines)
        if _is_heading(
            text,
            max_size=max_size,
            bold_ratio=bold_ratio,
            body_size=body_size,
        ):
            blocks.append(
                TextBlock(
                    text=text,
                    page=page.number,
                    is_heading=True,
                    heading_level=_heading_level(text, max_size, body_size),
                    font_size=max_size,
                    bold=bold_ratio >= 0.5,
                )
            )
        else:
            blocks.append(
                TextBlock(
                    text=text,
                    page=page.number,
                    font_size=max_size,
                    bold=bold_ratio >= 0.5,
                )
            )
    return blocks


def extract_pdf(
    path: Path,
    document: ManifestDocument,
    *,
    include_toc: bool = False,
) -> ExtractionResult:
    """Extract headings/paragraphs with PDF page numbers."""

    if not path.exists():
        raise PdfExtractionError(f"PDF not found: {path}")

    try:
        pdf = pymupdf.open(path)
    except Exception as exc:  # pymupdf raises various exceptions
        raise PdfExtractionError(f"Cannot open {path.name}: {exc}") from exc

    try:
        if pdf.needs_pass:
            raise PdfExtractionError(f"{path.name} is encrypted and needs a password")
        total_pages = pdf.page_count
        if total_pages == 0:
            raise PdfExtractionError(f"{path.name} has no pages")

        start = (document.page_start or 1) - 1
        end = document.page_end or total_pages
        start = max(0, min(start, total_pages - 1))
        end = max(start + 1, min(end, total_pages))

        pages: list[_Page] = []
        for page_index in range(start, end):
            page = pdf[page_index]
            page_number = page_index + 1
            lines = _extract_lines(page, page_number)
            page_info = _Page(
                number=page_number,
                width=float(page.rect.width),
                height=float(page.rect.height),
                lines=lines,
                image_count=len(page.get_images(full=True)),
                is_toc=_is_toc_page(lines),
            )
            pages.append(page_info)

        body_size = _body_font_size(pages)
        repeated_top, repeated_bottom = _repeated_header_footer_keys(
            pages, body_size
        )

        blocks: list[TextBlock] = []
        empty_pages: list[int] = []
        garbled_pages: list[int] = []
        warnings: list[str] = []

        is_arabic = (document.language or "").lower().startswith("ar")
        for page in pages:
            if page.is_toc and not include_toc:
                continue
            if is_arabic and _looks_garbled_arabic(
                " ".join(line.text for line in page.lines)
            ):
                garbled_pages.append(page.number)
                continue
            page_text_len = sum(len(line.text.strip()) for line in page.lines)
            if page_text_len < 20:
                empty_pages.append(page.number)
                if page.image_count:
                    warnings.append(
                        f"{path.name}: page {page.number} appears to be scanned "
                        "(little text and images). OCR is not enabled in Sprint 1."
                    )
                continue
            blocks.extend(
                _page_blocks(page, repeated_top, repeated_bottom, body_size)
            )

        if not blocks:
            warnings.append(
                f"{path.name}: no extractable text. The PDF may be scanned; "
                "OCR is not enabled in Sprint 1."
            )

        if empty_pages:
            preview = ", ".join(str(page) for page in empty_pages[:10])
            suffix = "..." if len(empty_pages) > 10 else ""
            warnings.append(
                f"{path.name}: {len(empty_pages)} page(s) with little/no text "
                f"({preview}{suffix})."
            )

        if garbled_pages:
            preview = ", ".join(str(page) for page in garbled_pages[:10])
            suffix = "..." if len(garbled_pages) > 10 else ""
            warnings.append(
                f"{path.name}: {len(garbled_pages)} Arabic page(s) have a broken "
                f"font encoding and were skipped ({preview}{suffix}). "
                "OCR is required to index them."
            )

        return ExtractionResult(
            page_count=len(pages),
            blocks=blocks,
            empty_pages=empty_pages,
            garbled_pages=garbled_pages,
            warnings=warnings,
        )
    finally:
        pdf.close()
