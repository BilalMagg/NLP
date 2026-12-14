"""End-to-end dry-run test for the ingestion CLI."""

from __future__ import annotations

import json
from types import SimpleNamespace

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


class _FakeTime:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class _FakeProvider:
    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(list(texts))
        return [[float(index)] for index in range(len(texts))]


def test_embed_chunks_respects_requests_per_minute(monkeypatch) -> None:
    fake_time = _FakeTime()
    monkeypatch.setattr(ingest, "time", fake_time)
    provider = _FakeProvider()
    chunks = [SimpleNamespace(embed_text=f"text {index}") for index in range(4)]

    vectors = ingest._embed_chunks(
        provider,
        chunks,
        batch_size=2,
        label="test",
        requests_per_minute=60,
    )

    assert len(vectors) == 4
    assert provider.batches == [["text 0", "text 1"], ["text 2", "text 3"]]
    # Two items at 60/minute => one second of pacing per item.
    assert fake_time.sleeps == [2.0]


def test_embed_chunks_without_limit_does_not_sleep(monkeypatch) -> None:
    fake_time = _FakeTime()
    monkeypatch.setattr(ingest, "time", fake_time)
    provider = _FakeProvider()
    chunks = [SimpleNamespace(embed_text=f"text {index}") for index in range(4)]

    ingest._embed_chunks(provider, chunks, batch_size=2, label="test")

    assert fake_time.sleeps == []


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
