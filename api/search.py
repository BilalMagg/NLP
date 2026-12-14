"""Hybrid search CLI (dense Gemini/bge-m3 + lexical sparse, fused with RRF).

Examples
--------
    python search.py "Que faire en cas d'hémorragie externe ?"
    python search.py "إصابات الحروق" --language ar --limit 5
    python search.py "CPR compression depth" --doc erc-2021-bls --json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Sequence

from config import Settings, get_settings
from embeddings import build_embedding_provider
from qdrant_store import (
    QdrantStoreError,
    build_filter,
    create_client,
    search,
)

logger = logging.getLogger("search")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Search the indexed first-aid protocol corpus."
    )
    parser.add_argument("query", nargs="+", help="Question or keywords")
    parser.add_argument(
        "--collection",
        help="Qdrant collection name (default: COLLECTION_NAME)",
    )
    parser.add_argument("--limit", type=int, default=8, help="Number of results")
    parser.add_argument(
        "--prefetch",
        type=int,
        default=40,
        help="Candidates fetched per retriever before fusion",
    )
    parser.add_argument(
        "--language",
        action="append",
        default=[],
        help="Filter by ISO language code (repeatable, e.g. fr, ar, en)",
    )
    parser.add_argument(
        "--doc",
        action="append",
        default=[],
        help="Filter by doc_id (repeatable)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON",
    )
    parser.add_argument("--log-level", default=None)
    return parser


def _utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # pragma: no cover
                pass


def _snippet(text: str, limit: int = 420) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def _run(args: argparse.Namespace, settings: Settings) -> list[dict]:
    collection = args.collection or settings.collection_name
    query_text = " ".join(args.query).strip()
    if not query_text:
        raise ValueError("query must not be empty")
    if args.limit <= 0:
        raise ValueError("--limit must be > 0")

    query_filter = build_filter(
        languages=args.language,
        doc_ids=args.doc,
    )

    with build_embedding_provider(settings) as provider:
        dense_query = provider.embed_query(query_text)
        if provider.dimension is not None and len(dense_query) != provider.dimension:
            logger.warning(
                "Provider returned %d dimensions, expected %d",
                len(dense_query),
                provider.dimension,
            )

        client = create_client(
            settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            timeout=settings.request_timeout,
        )
        try:
            if not client.collection_exists(collection):
                raise QdrantStoreError(
                    f"Collection {collection!r} does not exist. "
                    "Run `make ingest` first."
                )
            hits = search(
                client,
                collection,
                dense_query=dense_query,
                query_text=query_text,
                limit=args.limit,
                prefetch_limit=args.prefetch,
                query_filter=query_filter,
            )
        finally:
            client.close()

    return [
        {
            "rank": rank,
            "score": round(hit.score, 6),
            "citation": hit.citation,
            "doc_id": hit.payload.get("doc_id"),
            "section": hit.section,
            "page": hit.page,
            "page_end": hit.payload.get("page_end"),
            "language": hit.language,
            "organization": hit.payload.get("organization"),
            "url": hit.payload.get("url"),
            "text": hit.text,
        }
        for rank, hit in enumerate(hits, start=1)
    ]


def main(argv: Sequence[str] | None = None) -> int:
    _utf8_stdout()
    args = build_parser().parse_args(argv)
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, args.log_level or settings.log_level, logging.INFO),
        format="%(levelname)s %(name)s: %(message)s",
    )
    # Avoid logging outbound URLs/headers that could contain credentials.
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    try:
        results = _run(args, settings)
    except QdrantStoreError as exc:
        logger.error("%s", exc)
        return 2
    except Exception as exc:
        logger.exception("Search failed: %s", exc)
        return 1

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0

    if not results:
        print("No results.")
        return 0

    for item in results:
        print(
            f"\n[{item['rank']}] score={item['score']}  {item['citation']}"
            + (f"  ({item['language']})" if item["language"] else "")
        )
        print(f"    doc_id={item['doc_id']}  page={item['page']}")
        print("    " + _snippet(item["text"]).replace("\n", "\n    "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
