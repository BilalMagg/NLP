"""Download the public protocol corpus described in ``manifest.json``.

The PDFs are intentionally git-ignored: only the manifest (title, organisation,
URL, licence, SHA256) is committed.  This script downloads each file, checks
its SHA256 against the manifest and skips files that are already valid.

Usage (from ``assistant-secours-ia/``)::

    python scripts/download_corpus.py
    python scripts/download_corpus.py --force
    python scripts/download_corpus.py --only erc-2021-bls
    python scripts/download_corpus.py --check

Run it with the local virtualenv (``.venv/Scripts/python.exe`` on Windows) or
with ``make corpus``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import httpx

DEFAULT_MANIFEST = Path("data/protocoles/manifest.json")
USER_AGENT = "assistant-secours-ia/0.1 (corpus downloader; educational project)"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"Manifest not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def save_manifest(path: Path, manifest: dict) -> None:
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _matches(path: Path, expected: str | None) -> bool:
    if not path.exists():
        return False
    if not expected:
        return True
    return sha256_file(path).lower() == expected.lower()


def download(
    client: httpx.Client,
    url: str,
    destination: Path,
    *,
    expected_sha256: str | None,
    force: bool,
) -> str:
    """Download one PDF and return ``downloaded``/``skipped``/``updated``."""

    if not force and _matches(destination, expected_sha256):
        print(f"  = {destination.name} (already present, hash OK)")
        return "skipped"

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    print(f"  ↓ {url}")

    with client.stream("GET", url, follow_redirects=True) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length") or 0)
        written = 0
        with partial.open("wb") as handle:
            for chunk in response.iter_bytes():
                handle.write(chunk)
                written += len(chunk)
                if total:
                    percent = written * 100 // total
                    print(
                        f"\r    {written / 1_048_576:.1f}/{total / 1_048_576:.1f} MiB "
                        f"({percent}%)",
                        end="",
                        flush=True,
                    )
        if total:
            print()

    actual = sha256_file(partial)
    if expected_sha256 and actual.lower() != expected_sha256.lower():
        partial.unlink(missing_ok=True)
        raise ValueError(
            f"SHA256 mismatch for {destination.name}: expected "
            f"{expected_sha256}, got {actual}"
        )

    partial.replace(destination)
    print(f"  ✓ {destination.name} ({actual[:12]}…)")
    return "downloaded"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        help="Download only this doc_id (repeatable or comma-separated)",
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-download even when hashes match"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only verify existing files; do not download",
    )
    parser.add_argument(
        "--update-hashes",
        action="store_true",
        help="Write the computed SHA256 back to the manifest",
    )
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args(argv)

    manifest_path = args.manifest
    manifest = load_manifest(manifest_path)
    base = manifest_path.parent

    wanted: set[str] = set()
    for value in args.only:
        wanted.update(part.strip() for part in value.split(",") if part.strip())

    documents = manifest.get("documents", [])
    if wanted:
        documents = [doc for doc in documents if doc.get("doc_id") in wanted]
        missing = wanted - {doc.get("doc_id") for doc in documents}
        if missing:
            print(f"Unknown doc_id(s): {', '.join(sorted(missing))}", file=sys.stderr)
            return 2

    failures: list[str] = []
    counts = {"downloaded": 0, "skipped": 0}
    changed = False

    with httpx.Client(
        timeout=args.timeout,
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
    ) as client:
        for doc in documents:
            name = doc.get("file", "?")
            url = doc.get("url")
            expected = doc.get("sha256")
            destination = base / name
            print(f"- {doc.get('doc_id', name)}")

            if not url:
                print("  ! no URL in manifest; skipped")
                failures.append(name)
                continue

            if args.check:
                if _matches(destination, expected):
                    print("  = hash OK")
                    counts["skipped"] += 1
                else:
                    print("  ✗ missing or hash mismatch")
                    failures.append(name)
                continue

            try:
                result = download(
                    client,
                    url,
                    destination,
                    expected_sha256=expected,
                    force=args.force,
                )
            except Exception as exc:
                print(f"  ✗ {exc}", file=sys.stderr)
                failures.append(name)
                continue

            counts[result] += 1
            actual = sha256_file(destination)
            if args.update_hashes and actual.lower() != (expected or "").lower():
                doc["sha256"] = actual
                changed = True

    if args.update_hashes and changed:
        save_manifest(manifest_path, manifest)
        print(f"Updated hashes in {manifest_path}")

    print(
        f"\nDone: {counts['downloaded']} downloaded, "
        f"{counts['skipped']} already valid, {len(failures)} failed."
    )
    if failures:
        print("Failed: " + ", ".join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
