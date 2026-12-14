"""Ingestion CLI: PDFs -> chunks -> dense + sparse vectors -> Qdrant.

Examples
--------
    python ingest.py --dry-run
    python ingest.py --verify-hashes
    python ingest.py --recreate
    python ingest.py --doc erc-2021-bls --doc erc-2021-first-aid
    python ingest.py --json

Inside Docker::

    docker compose run --rm ingest --verify-hashes
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Iterable, Sequence

from config import Settings, get_settings
from chunking import chunk_document
from embeddings import EmbeddingProvider, build_embedding_provider
from manifest import ManifestError, load_manifest, verify_hashes
from models import Chunk, DocumentChunks, IngestionSummary, ManifestDocument
from pdf_extract import PdfExtractionError, extract_pdf
from qdrant_store import (
    CollectionMismatchError,
    QdrantStoreError,
    collection_summary,
    create_client,
    delete_document,
    ensure_collection,
    upsert_chunks,
)

logger = logging.getLogger("ingest")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest the official first-aid protocol corpus into Qdrant."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Path to manifest.json (default: DATA_DIR/manifest.json)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Directory containing the PDFs (default: data/protocoles)",
    )
    parser.add_argument(
        "--collection",
        help="Qdrant collection name (default: COLLECTION_NAME)",
    )
    parser.add_argument(
        "--doc",
        action="append",
        default=[],
        help="Only ingest this doc_id (repeatable or comma-separated)",
    )
    parser.add_argument(
        "--limit-docs",
        type=int,
        default=None,
        help="Only ingest the first N selected documents",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the collection before ingesting",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Keep existing points for the selected documents "
        "instead of replacing them",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Extract and chunk only; no embeddings and no Qdrant writes",
    )
    parser.add_argument(
        "--verify-hashes",
        action="store_true",
        help="Verify each PDF against the SHA256 recorded in the manifest",
    )
    parser.add_argument(
        "--save-chunks",
        type=Path,
        nargs="?",
        const=Path("data/protocoles/.chunks_preview.jsonl"),
        help="Write the produced chunks as JSONL for inspection",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the ingestion summary as JSON",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        help="DEBUG, INFO, WARNING, ERROR (default: LOG_LEVEL)",
    )
    return parser


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Never log outbound request URLs/headers at INFO: they may contain
    # provider credentials or private endpoints.
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # pragma: no cover - exotic consoles
                pass


def _selected_docs(
    documents: Sequence[ManifestDocument],
    requested: Iterable[str],
    limit: int | None,
) -> list[ManifestDocument]:
    wanted: set[str] = set()
    for value in requested:
        wanted.update(part.strip() for part in value.split(",") if part.strip())

    selected = documents
    if wanted:
        selected = [doc for doc in documents if doc.doc_id in wanted]
        missing = wanted - {doc.doc_id for doc in selected}
        if missing:
            raise ManifestError(
                "Unknown --doc value(s): "
                + ", ".join(sorted(missing))
                + ". Available: "
                + ", ".join(doc.doc_id for doc in documents)
            )
    if limit is not None:
        if limit < 0:
            raise ValueError("--limit-docs must be >= 0")
        selected = selected[:limit]
    return list(selected)


def _write_chunks(path: Path, documents: Sequence[DocumentChunks]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for document in documents:
            for chunk in document.chunks:
                record = {
                    "doc_id": chunk.doc_id,
                    "chunk_index": chunk.chunk_index,
                    "citation": chunk.citation,
                    "section": chunk.section,
                    "page": chunk.page,
                    "page_end": chunk.page_end,
                    "char_count": chunk.char_count,
                    "text": chunk.text,
                }
                line = json.dumps(record, ensure_ascii=False)
                # Escape Unicode line separators so JSONL stays line-oriented
                # for shell tools and `splitlines()` readers.
                line = (
                    line.replace("\u2028", "\\u2028")
                    .replace("\u2029", "\\u2029")
                    .replace("\x85", "\\u0085")
                )
                handle.write(line + "\n")
    logger.info("Wrote chunk preview to %s", path)


def _embed_chunks(
    provider: EmbeddingProvider,
    chunks: Sequence[Chunk],
    batch_size: int,
    label: str,
    requests_per_minute: int = 0,
) -> list[list[float]]:
    vectors: list[list[float]] = []
    total = len(chunks)
    started = time.monotonic()
    sent = 0
    for start in range(0, total, batch_size):
        # Pace the *content items* sent to the provider.  Gemini counts each
        # item inside batchEmbedContents against its free-tier request quota.
        if requests_per_minute > 0 and sent:
            target_elapsed = sent * 60.0 / requests_per_minute
            delay = target_elapsed - (time.monotonic() - started)
            if delay > 0:
                logger.debug("  rate limit: sleeping %.1fs", delay)
                time.sleep(delay)
        batch = chunks[start : start + batch_size]
        vectors.extend(provider.embed_documents([chunk.embed_text for chunk in batch]))
        sent += len(batch)
        done = min(start + len(batch), total)
        logger.info("  embedded %s/%s chunks (%s)", done, total, label)
    return vectors


def _run(args: argparse.Namespace, settings: Settings) -> IngestionSummary:
    data_dir = (args.data_dir or settings.data_dir).resolve()
    manifest_path = (
        args.manifest.resolve()
        if args.manifest
        else (
            settings.resolved_manifest_path
            if settings.manifest_path
            else data_dir / "manifest.json"
        )
    )
    collection = args.collection or settings.collection_name

    manifest = load_manifest(manifest_path, require_files=True)
    logger.info(
        "Manifest %s: %d document(s) in %s",
        manifest_path,
        len(manifest.documents),
        data_dir,
    )

    if args.verify_hashes:
        problems = verify_hashes(manifest, manifest_path.parent)
        if problems:
            raise ManifestError(
                "SHA256 verification failed:\n  " + "\n  ".join(problems)
            )
        logger.info("SHA256 verified for %d document(s)", len(manifest.documents))

    documents = _selected_docs(manifest.documents, args.doc, args.limit_docs)
    if not documents:
        raise ManifestError("No documents selected for ingestion")

    summary = IngestionSummary(documents=0, pages=0, chunks=0)

    provider: EmbeddingProvider | None = None
    client = None
    dimension: int | None = None

    try:
        if not args.dry_run:
            provider = build_embedding_provider(settings)
            logger.info(
                "Embedding provider: %s (%s)",
                provider.name,
                provider.model,
            )
            dimension = provider.dimension
            if dimension is None:
                probe = provider.embed_query("dimension probe")
                dimension = len(probe)
                provider.dimension = dimension
                logger.info("Detected embedding dimension: %d", dimension)

            client = create_client(
                settings.qdrant_url,
                api_key=settings.qdrant_api_key,
                timeout=settings.request_timeout,
            )
            created = ensure_collection(
                client,
                collection,
                dimension,
                recreate=args.recreate,
            )
            if created:
                logger.info("Initialised Qdrant collection %s", collection)
            else:
                logger.info("Using existing Qdrant collection %s", collection)

        prepared: list[DocumentChunks] = []
        for index, document in enumerate(documents, start=1):
            pdf_path = document.path(manifest_path.parent)
            logger.info(
                "[%d/%d] %s — %s",
                index,
                len(documents),
                document.doc_id,
                pdf_path.name,
            )
            extraction = extract_pdf(pdf_path, document)
            document_chunks = chunk_document(
                extraction,
                document,
                chunk_size=settings.chunk_size,
                overlap=settings.chunk_overlap,
                min_chunk_size=settings.min_chunk_size,
            )
            for warning in document_chunks.warnings:
                logger.warning("%s", warning)
            logger.info(
                "  %d pages, %d chunks, %d chars",
                document_chunks.page_count,
                len(document_chunks.chunks),
                document_chunks.char_total,
            )
            prepared.append(document_chunks)

            summary.documents += 1
            summary.pages += document_chunks.page_count
            summary.chunks += len(document_chunks.chunks)
            summary.garbled_pages += len(document_chunks.garbled_pages)
            summary.warnings.extend(document_chunks.warnings)

        if args.save_chunks:
            _write_chunks(args.save_chunks, prepared)

        if args.dry_run:
            logger.info("Dry run: no embeddings computed, Qdrant untouched")
            return summary

        assert provider is not None and client is not None and dimension is not None
        if settings.embed_requests_per_minute:
            logger.info(
                "Embedding rate limit: %d request(s)/minute",
                settings.embed_requests_per_minute,
            )
        for document_chunks in prepared:
            chunks = document_chunks.chunks
            if not chunks:
                summary.skipped_documents.append(
                    document_chunks.document.doc_id
                )
                continue

            vectors = _embed_chunks(
                provider,
                chunks,
                settings.embed_batch_size,
                document_chunks.document.doc_id,
                requests_per_minute=settings.embed_requests_per_minute,
            )
            if not args.append:
                delete_document(client, collection, document_chunks.document.doc_id)
            upsert_chunks(
                client,
                collection,
                chunks,
                vectors,
                batch_size=max(settings.embed_batch_size, 64),
            )
            summary.embedded_chunks += len(vectors)

        stats = collection_summary(client, collection)
        logger.info(
            "Collection %s: %s point(s), dense=%s, sparse=%s",
            collection,
            stats.get("points"),
            stats.get("dense_dimension"),
            stats.get("sparse"),
        )
        return summary
    finally:
        if provider is not None:
            provider.close()
        if client is not None:
            client.close()


def main(argv: Sequence[str] | None = None) -> int:
    _utf8_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = get_settings()
    _configure_logging(args.log_level or settings.log_level)

    try:
        summary = _run(args, settings)
    except (ManifestError, PdfExtractionError, QdrantStoreError) as exc:
        logger.error("%s", exc)
        if isinstance(exc, CollectionMismatchError):
            logger.error("Hint: re-run with --recreate to rebuild the collection.")
        return 2
    except KeyboardInterrupt:
        logger.error("Interrupted")
        return 130
    except Exception as exc:
        logger.exception("Ingestion failed: %s", exc)
        return 1

    if args.json:
        print(json.dumps(summary.model_dump(), ensure_ascii=False, indent=2))
    else:
        print(
            f"Done: {summary.documents} document(s), {summary.pages} page(s), "
            f"{summary.chunks} chunk(s), {summary.embedded_chunks} embedded."
        )
        if summary.garbled_pages:
            print(
                f"{summary.garbled_pages} page(s) skipped due to broken font "
                "encoding (OCR required; see warnings)."
            )
        if summary.skipped_documents:
            print("Skipped (no text): " + ", ".join(summary.skipped_documents))
        if summary.warnings:
            print(f"{len(summary.warnings)} warning(s); see logs above.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
