"""Tests for the lexical sparse encoder."""

from __future__ import annotations

import pytest

from sparse import (
    encode_document,
    encode_query,
    normalize_for_search,
    stable_hash,
    tokenize,
)


def test_normalize_removes_french_accents() -> None:
    assert normalize_for_search("Hémorragie ÉLEVÉE, brûlure") == (
        "hemorragie elevee, brulure"
    )


def test_normalize_arabic_presentation_forms_and_diacritics() -> None:
    # Presentation forms + alef variants + ta marbuta are folded together.
    assert normalize_for_search("ﺍﻹﺳﻌﺎﻓﺎﺕ ﺍﻷﻭﻟﻴﺔ") == "الاسعافات الاوليه"
    assert normalize_for_search("مُعَالَجَة") == "معالجه"


def test_tokenize_keeps_numbers_and_drops_one_letter_words() -> None:
    tokens = tokenize("CPR 30:2 A l'aide d'un défibrillateur")
    assert "cpr" in tokens
    assert "30" in tokens
    assert "2" in tokens
    assert "aide" in tokens
    assert "defibrillateur" in tokens
    assert "a" not in tokens


@pytest.mark.parametrize("text", ["", "   ", "!!! ...", "ا و ي"])
def test_empty_or_meaningless_text_has_no_sparse_vector(text: str) -> None:
    encoding = encode_document(text)
    assert not encoding
    assert encoding.indices == []
    assert encoding.values == []


def test_stable_hash_is_deterministic_and_32_bits() -> None:
    first = stable_hash("hemorragie")
    assert first == stable_hash("hemorragie")
    assert 0 <= first < 2**32


def test_encoding_is_deterministic_and_sorted() -> None:
    text = "Hémorragie hémorragie brûlure pansement"
    first = encode_document(text)
    second = encode_query(text)
    assert first == second
    assert first.indices == sorted(first.indices)
    assert len(first.indices) == len(set(first.indices))
    assert all(value > 0 for value in first.values)


def test_repeated_terms_receive_higher_weight() -> None:
    once = encode_document("pansement")
    repeated = encode_document("pansement pansement")
    weights_once = dict(zip(once.indices, once.values))
    weights_repeated = dict(zip(repeated.indices, repeated.values))
    index = next(iter(weights_once))
    assert weights_repeated[index] > weights_once[index]
