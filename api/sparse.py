"""Self-contained lexical sparse vectors for Qdrant hybrid search.

We intentionally avoid a second ML model for keyword search.  Each chunk is
tokenised, normalised (accents, Arabic diacritics/presentation forms) and
hashed into a Qdrant sparse vector.  Qdrant's ``Modifier.IDF`` turns the
stored term frequencies into BM25-like weights at query time.

This keeps the sovereign stack light while giving the hybrid retriever a real
lexical signal for French, Arabic and English.
"""

from __future__ import annotations

import math
import re
import unicodedata
import zlib
from collections import Counter
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")
_LATIN_COMBINING_RE = re.compile(r"[\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20ff\ufe20-\ufe2f]")


@dataclass(frozen=True, slots=True)
class SparseEncoding:
    indices: list[int]
    values: list[float]

    def __bool__(self) -> bool:
        return bool(self.indices)


def normalize_for_search(text: str) -> str:
    """Normalise text for accent/diacritic-insensitive lexical matching."""

    text = unicodedata.normalize("NFKC", text).casefold()
    text = _ARABIC_DIACRITICS_RE.sub("", text)
    text = text.replace("\u0640", "")  # Arabic tatweel
    text = re.sub(r"[\u0623\u0625\u0622\u0671]", "\u0627", text)  # alef variants
    text = text.replace("\u0649", "\u064a")  # alef maksura -> yeh
    text = text.replace("\u0626", "\u064a")  # yeh hamza -> yeh
    text = text.replace("\u0624", "\u0648")  # waw hamza -> waw
    text = text.replace("\u0629", "\u0647")  # ta marbuta -> ha
    # Latin accents: decompose then drop combining marks.
    text = unicodedata.normalize("NFD", text)
    text = _LATIN_COMBINING_RE.sub("", text)
    return text


def tokenize(text: str, *, min_length: int = 2) -> list[str]:
    tokens: list[str] = []
    for token in _TOKEN_RE.findall(normalize_for_search(text)):
        if token.isdigit():
            tokens.append(token)
        elif len(token) >= min_length:
            tokens.append(token)
    return tokens


def stable_hash(token: str) -> int:
    """Deterministic 32-bit index (safe across processes/runs)."""

    return zlib.crc32(token.encode("utf-8")) & 0xFFFFFFFF


def _encode(text: str) -> SparseEncoding:
    counts = Counter(tokenize(text))
    if not counts:
        return SparseEncoding(indices=[], values=[])

    merged: dict[int, float] = {}
    for token, count in counts.items():
        index = stable_hash(token)
        weight = 1.0 + math.log(count)
        merged[index] = merged.get(index, 0.0) + weight

    indices = sorted(merged)
    values = [round(merged[index], 6) for index in indices]
    return SparseEncoding(indices=indices, values=values)


def encode_document(text: str) -> SparseEncoding:
    return _encode(text)


def encode_query(text: str) -> SparseEncoding:
    return _encode(text)
