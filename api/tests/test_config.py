"""Tests for settings validation and provider defaults."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from config import Settings


def _settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_chunk_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP"):
        _settings(chunk_size=200, chunk_overlap=200)


def test_min_chunk_size_must_fit() -> None:
    with pytest.raises(ValidationError, match="MIN_CHUNK_SIZE"):
        _settings(chunk_size=200, chunk_overlap=0, min_chunk_size=201)


def test_log_level_is_normalised() -> None:
    assert _settings(log_level="debug").log_level == "DEBUG"
    with pytest.raises(ValidationError):
        _settings(log_level="verbose")


def test_provider_defaults_and_overrides() -> None:
    assert _settings(embedding_provider="gemini").resolved_embedding_model == (
        "gemini-embedding-001"
    )
    assert _settings(embedding_provider="gemini").resolved_embedding_dim == 768
    assert _settings(embedding_provider="ollama").resolved_embedding_dim == 1024
    assert (
        _settings(embedding_provider="gemini", embedding_model="custom").resolved_embedding_model
        == "custom"
    )
    assert (
        _settings(embedding_provider="ollama", embedding_dim=512).resolved_embedding_dim
        == 512
    )


def test_openai_provider_requires_an_explicit_model() -> None:
    with pytest.raises(ValueError, match="EMBEDDING_MODEL"):
        _ = _settings(embedding_provider="openai_compatible").resolved_embedding_model


def test_manifest_path_resolution() -> None:
    settings = _settings(data_dir=Path("corpus"))
    assert settings.resolved_manifest_path == Path("corpus/manifest.json")
    explicit = _settings(data_dir=Path("corpus"), manifest_path=Path("m.json"))
    assert explicit.resolved_manifest_path == Path("m.json")


def test_blank_optional_values_are_treated_as_unset() -> None:
    settings = _settings(
        embedding_dim="",
        embedding_model=" ",
        gemini_api_key="",
        openai_base_url="",
        manifest_path="",
    )
    assert settings.embedding_dim is None
    assert settings.embedding_model is None
    assert settings.gemini_api_key is None
    assert settings.openai_base_url is None
    assert settings.manifest_path is None
    assert settings.resolved_embedding_dim == 768


def test_env_example_is_loadable() -> None:
    """The committed sample environment must not break Settings parsing."""

    env_example = Path(__file__).resolve().parents[2] / ".env.example"
    settings = Settings(_env_file=env_example)
    assert settings.embedding_provider == "gemini"
    assert settings.embedding_dim is None
    assert settings.gemini_api_key is None
    assert settings.resolved_embedding_dim == 768
