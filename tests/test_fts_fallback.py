from __future__ import annotations

import pytest

from app.config import reset_settings_cache
from app.rag.retrieve import retrieve


def test_fts_only_when_embeddings_disabled(monkeypatch: pytest.MonkeyPatch, store) -> None:
    monkeypatch.setenv("EMBEDDING_PROVIDER", "none")
    reset_settings_cache()
    from app.config import get_settings

    settings = get_settings()
    assert settings.embeddings_enabled is False
    assert settings.retrieval_mode == "fts"

    def _boom(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("embedder should not be used in FTS-only mode")

    monkeypatch.setattr("app.rag.retrieve.get_embedder", _boom)
    result = retrieve(store, "O que é o split payment?", settings=settings)
    assert result.mode == "fts"
    assert result.hits
    matched = any(
        "31" in hit.citation_path or "split payment" in hit.body.lower()
        for hit in result.hits
    )
    assert matched


def test_hybrid_mode_uses_both_signals(store, settings) -> None:
    assert settings.embeddings_enabled is True
    result = retrieve(store, "alíquota de referência do IBS", settings=settings)
    assert result.mode == "hybrid"
    assert result.hits
