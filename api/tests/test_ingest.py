"""End-to-end dry-run test for the ingestion CLI."""

from __future__ import annotations

import json

import pymupdf

import ingest
from models import sha256_file


def _make_pdf(path) -> None:
    document = pymupdf.open()
    for index in range(2):
        page = document.new_page(width=595, height=842)
        page.insert_text(
            (72, 80), f"{index + 1}. Section", fontsize=18, fontname="hebo"
        )
        page.insert_textbox(
            pymupdf.Rect(72, 120, 520, 400),
            (
                "Comprimer une hémorragie externe avec un pansement stérile. "
                "Allonger la victime et appeler les secours."
            ),
            fontsize=11,
        )
    document.save(path)
    document.close()


def test_dry_run_chunks_without_embeddings_or_qdrant(tmp_path, capsys) -> None:
    pdf = tmp_path / "guide.pdf"
    _make_pdf(pdf)
    manifest = {
        "version": 1,
        "documents": [
            {
                "file": "guide.pdf",
                "doc_id": "guide",
                "title": "Guide",
                "organization": "Croix-Rouge",
                "language": "fr",
                "sha256": sha256_file(pdf),
            }
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    preview = tmp_path / "chunks.jsonl"

    code = ingest.main(
        [
            "--manifest",
            str(manifest_path),
            "--data-dir",
            str(tmp_path),
            "--dry-run",
            "--verify-hashes",
            "--save-chunks",
            str(preview),
            "--json",
        ]
    )

    assert code == 0
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary["documents"] == 1
    assert summary["pages"] == 2
    assert summary["chunks"] >= 1
    assert summary["embedded_chunks"] == 0

    records = [
        json.loads(line)
        for line in preview.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert records
    assert records[0]["doc_id"] == "guide"
    assert records[0]["citation"].startswith("Guide")


def test_unknown_doc_id_returns_error(tmp_path) -> None:
    pdf = tmp_path / "guide.pdf"
    _make_pdf(pdf)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "version": 1,
                "documents": [
                    {
                        "file": "guide.pdf",
                        "doc_id": "guide",
                        "title": "Guide",
                        "organization": "Croix-Rouge",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    code = ingest.main(
        [
            "--manifest",
            str(manifest_path),
            "--data-dir",
            str(tmp_path),
            "--dry-run",
            "--doc",
            "unknown",
        ]
    )
    assert code == 2


def test_hash_mismatch_returns_error(tmp_path) -> None:
    pdf = tmp_path / "guide.pdf"
    _make_pdf(pdf)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "version": 1,
                "documents": [
                    {
                        "file": "guide.pdf",
                        "doc_id": "guide",
                        "title": "Guide",
                        "organization": "Croix-Rouge",
                        "sha256": "00" * 32,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    code = ingest.main(
        [
            "--manifest",
            str(manifest_path),
            "--data-dir",
            str(tmp_path),
            "--dry-run",
            "--verify-hashes",
        ]
    )
    assert code == 2
