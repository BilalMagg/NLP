"""Tests for PDF extraction, header/footer removal and page metadata."""

from __future__ import annotations

import pymupdf
import pytest

from models import ManifestDocument
from pdf_extract import (
    PdfExtractionError,
    _clean_text,
    _looks_garbled_arabic,
    extract_pdf,
)


def _document(**overrides: object) -> ManifestDocument:
    values = {
        "file": "guide.pdf",
        "doc_id": "guide",
        "title": "Guide",
        "organization": "Croix-Rouge",
        "language": "fr",
    }
    values.update(overrides)
    return ManifestDocument(**values)


def _make_pdf(path, *, pages: int = 4, body: str = "") -> None:
    document = pymupdf.open()
    for index in range(pages):
        page = document.new_page(width=595, height=842)
        page.insert_text((72, 40), "GUIDE DE PREMIERS SECOURS", fontsize=9)
        page.insert_text(
            (72, 90),
            f"{index + 1}. Section {index + 1}",
            fontsize=16,
            fontname="hebo",
        )
        page.insert_textbox(
            pymupdf.Rect(72, 110, 520, 400),
            body
            or (
                "Une hémorragie externe est une perte de sang visible. "
                "Comprimer la plaie avec un pansement stérile. "
                "Allonger la victime et appeler les secours."
            ),
            fontsize=10,
        )
        page.insert_text((300, 820), str(index + 1), fontsize=9)
    document.save(path)
    document.close()


def test_extract_pdf_detects_headings_and_pages(tmp_path) -> None:
    path = tmp_path / "guide.pdf"
    _make_pdf(path)

    result = extract_pdf(path, _document())

    assert result.page_count == 4
    assert result.empty_pages == []
    assert result.blocks
    assert result.heading_count >= 1
    texts = "\n".join(block.text for block in result.blocks)
    assert "hémorragie externe" in texts
    assert "GUIDE DE PREMIERS SECOURS" not in texts
    assert {block.page for block in result.blocks} == {1, 2, 3, 4}
    assert not any(block.text.strip() in {"1", "2", "3", "4"} for block in result.blocks)


def test_extract_pdf_respects_page_range(tmp_path) -> None:
    path = tmp_path / "guide.pdf"
    _make_pdf(path)

    result = extract_pdf(path, _document(page_start=2, page_end=3))

    assert result.page_count == 2
    assert {block.page for block in result.blocks} == {2, 3}


def test_scanned_pages_are_reported_not_silently_indexed(tmp_path) -> None:
    path = tmp_path / "scan.pdf"
    document = pymupdf.open()
    document.new_page(width=595, height=842)
    page = document.new_page(width=595, height=842)
    page.insert_text((72, 80), "Une page avec du texte.", fontsize=11)
    document.save(path)
    document.close()

    result = extract_pdf(path, _document(file="scan.pdf"))

    assert 1 in result.empty_pages
    assert any("little/no text" in warning for warning in result.warnings)
    assert all(block.page == 2 for block in result.blocks)


def test_missing_pdf_raises(tmp_path) -> None:
    with pytest.raises(PdfExtractionError, match="not found"):
        extract_pdf(tmp_path / "missing.pdf", _document())


def test_encrypted_pdf_raises(tmp_path) -> None:
    path = tmp_path / "protected.pdf"
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Secret", fontsize=12)
    document.save(
        path,
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="user",
        owner_pw="owner",
    )
    document.close()

    with pytest.raises(PdfExtractionError, match="encrypted"):
        extract_pdf(path, _document(file="protected.pdf"))


def test_clean_text_normalises_arabic_presentation_forms() -> None:
    assert _clean_text("ﺍﻹﺳﻌﺎﻓﺎﺕ ﺍﻷﻭﻟﻴﺔ") == "الإسعافات الأولية"


def test_garbled_arabic_font_is_detected() -> None:
    valid = (
        "ينبغي أن يكون الشخص المتصل هاتفيا قادرا على أن يطلع مصالح الإسعاف "
        "على المعلومات والبيانات التالية رقم الهاتف أو نقطة الاتصال التي "
        "يتحدث منها وعند الضرورة الإفصاح عن اسمه"
    )
    assert _looks_garbled_arabic(valid) is False

    broken = " ".join(
        ["! ر د", "# ا%*) ( ا% ي &%$ ر", "&j5 ] إ", "د ت ا", "و ص", "ل ا"]
        * 5
    )
    assert _looks_garbled_arabic(broken) is True
