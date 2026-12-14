"""Loading and validating ``data/protocoles/manifest.json``."""

from __future__ import annotations

import json
from pathlib import Path

from models import Manifest, ManifestDocument, sha256_file


class ManifestError(RuntimeError):
    """Raised when the corpus manifest is missing or inconsistent."""


def load_manifest(path: Path, *, require_files: bool = True) -> Manifest:
    if not path.exists():
        raise ManifestError(
            f"Manifest not found: {path}. "
            "Run `make corpus` to download the public protocol corpus, "
            "or create a manifest.json describing your PDFs."
        )

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestError(f"Invalid JSON in {path}: {exc}") from exc

    try:
        manifest = Manifest.model_validate(raw)
    except Exception as exc:  # pydantic ValidationError
        raise ManifestError(f"Invalid manifest {path}: {exc}") from exc

    manifest_dir = path.parent
    if require_files:
        missing = [
            doc.file for doc in manifest.documents if not doc.path(manifest_dir).exists()
        ]
        if missing:
            raise ManifestError(
                "Missing PDF(s) referenced by the manifest: "
                + ", ".join(missing)
                + ". Run `make corpus` or place them in "
                + str(manifest_dir)
            )
    return manifest


def verify_hashes(manifest: Manifest, manifest_dir: Path) -> list[str]:
    """Return a list of human-readable hash mismatches (empty when all match)."""

    problems: list[str] = []
    for doc in manifest.documents:
        if not doc.sha256:
            continue
        doc_path = doc.path(manifest_dir)
        if not doc_path.exists():
            problems.append(f"{doc.file}: file missing")
            continue
        actual = sha256_file(doc_path)
        if actual.lower() != doc.sha256.lower():
            problems.append(
                f"{doc.file}: sha256 mismatch (expected {doc.sha256}, got {actual})"
            )
    return problems


def documents_by_id(manifest: Manifest) -> dict[str, ManifestDocument]:
    return {doc.doc_id: doc for doc in manifest.documents}
