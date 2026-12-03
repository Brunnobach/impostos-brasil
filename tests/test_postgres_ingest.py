from __future__ import annotations

import os

import pytest


@pytest.mark.integration
def test_postgres_ingest_and_fts() -> None:
    url = os.environ.get("INTEGRATION_DATABASE_URL") or os.environ.get("DATABASE_URL", "")
    if not url.startswith("postgresql"):
        pytest.skip("PostgreSQL não configurado")

    from sqlalchemy import create_engine, text

    try:
        engine = create_engine(url, pool_pre_ping=True)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.commit()
    except Exception:
        pytest.skip("PostgreSQL indisponível")

    os.environ["DATABASE_URL"] = url
    os.environ["SKIP_DB_INIT"] = "false"
    from app.config import reset_settings_cache
    from app.corpus import load_fixture_corpora
    from app.db import get_session_factory, init_db, reset_engine
    from app.rag.pg_store import PostgresStore
    from ingest.store import persist_corpus

    reset_settings_cache()
    reset_engine()
    init_db()
    session = get_session_factory()()
    try:
        total = 0
        for parsed in load_fixture_corpora():
            total += persist_corpus(session, parsed)
        session.commit()
        assert total > 20
        store = PostgresStore(session)
        hits = store.search_fts("split payment", "LC-214-2025", 8)
        assert hits
        assert any("31" in hit.citation_path or "split" in hit.body.lower() for hit in hits)
    finally:
        session.close()
        reset_engine()
        reset_settings_cache()
