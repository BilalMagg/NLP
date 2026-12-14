"""Tests for manifest validation and hash verification."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from manifest import ManifestError, load_manifest, verify_hashes
from models import Manifest, ManifestDocument, sha256_file


def _doc(**overrides: object) -> dict:
    values = {
        "file": "guide.pdf",
        "doc_id": "guide",
        "title": "Guide",
        "organization": "Croix-Rouge",
        "language": "fr",
    }
    values.update(overrides)
    return values


def test_manifest_document_accepts_valid_entry() -> None:
    doc = ManifestDocument(**_doc())
    assert doc.doc_id == "guide"
    assert doc.language == "fr"


@pytest.mark.parametrize(
    "overrides",
    [
        {"file": "guide.txt"},
        {"file": "sub/guide.pdf"},
        {"doc_id": "Guide Avec Espaces"},
        {"language": "f"},
    ],
)
def test_manifest_document_rejects_invalid_entries(overrides: dict) -> None:
    with pytest.raises(ValidationError):
        ManifestDocument(**_doc(**overrides))


def test_manifest_rejects_duplicate_files_and_ids() -> None:
    with pytest.raises(ValidationError):
        Manifest.model_validate(
            {
                "version": 1,
                "documents": [_doc(), _doc(doc_id="other")],
            }
        )
    with pytest.raises(ValidationError):
        Manifest.model_validate(
            {
                "version": 1,
                "documents": [_doc(), _doc(file="other.pdf")],
            }
        )


def test_page_range_must_be_ordered() -> None:
    with pytest.raises(ValidationError):
        ManifestDocument(**_doc(page_start=10, page_end=2))


def test_load_manifest_missing_file(tmp_path) -> None:
    with pytest.raises(ManifestError, match="not found"):
        load_manifest(tmp_path / "manifest.json")


def test_load_manifest_validates_json(tmp_path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ManifestError, match="Invalid JSON"):
        load_manifest(path)


def test_load_manifest_checks_pdf_presence(tmp_path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps({"version": 1, "documents": [_doc()]}), encoding="utf-8"
    )
    with pytest.raises(ManifestError, match="Missing PDF"):
        load_manifest(path)

    (tmp_path / "guide.pdf").write_bytes(b"%PDF-1.4 fake")
    manifest = load_manifest(path)
    assert len(manifest.documents) == 1


def test_verify_hashes_detects_changes(tmp_path) -> None:
    pdf = tmp_path / "guide.pdf"
    pdf.write_bytes(b"original")
    digest = sha256_file(pdf)

    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "documents": [_doc(sha256=digest)],
            }
        ),
        encoding="utf-8",
    )
    manifest = load_manifest(path)
    assert verify_hashes(manifest, tmp_path) == []

    pdf.write_bytes(b"tampered")
    problems = verify_hashes(manifest, tmp_path)
    assert len(problems) == 1
    assert "sha256 mismatch" in problems[0]


def test_verify_hashes_reports_missing_files(tmp_path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "documents": [_doc(sha256="00" * 32)],
            }
        ),
        encoding="utf-8",
    )
    manifest = load_manifest(path, require_files=False)
    problems = verify_hashes(manifest, tmp_path)
    assert problems and problems[0].startswith("guide.pdf: file missing")
