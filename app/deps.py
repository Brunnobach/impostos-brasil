from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import lru_cache

from fastapi import Depends

from app.config import Settings, get_settings
from app.corpus import load_fixture_corpora
from app.rag.generate import run_query
from app.rag.memory_store import MemoryStore, documents_from_parsed
from app.rag.pg_store import PostgresStore
from app.rag.types import CorpusDocument, DocumentStore, Hit
from app.schemas import QueryResponse


class QueryService:
    def __init__(self, store: DocumentStore, settings: Settings) -> None:
        self.store = store
        self.settings = settings

    def query(self, question: str, source: str = "all") -> QueryResponse:
        return run_query(self.store, question, source=source, settings=self.settings)

    def get_provision(self, provision_id: int) -> CorpusDocument | None:
        return self.store.get_provision(provision_id)

    def lookup(self, query: str, source: str = "all", limit: int = 20) -> list[Hit]:
        return self.store.lookup(query, source, limit)


@lru_cache
def memory_store() -> MemoryStore:
    settings = get_settings()
    docs = documents_from_parsed(load_fixture_corpora(), settings.embedding_dim)
    return MemoryStore(docs, embedding_dim=settings.embedding_dim)


def get_store() -> Iterator[DocumentStore]:
    settings = get_settings()
    if settings.skip_db_init or not settings.database_url.startswith("postgresql"):
        yield memory_store()
        return
    from app.db import get_session_factory

    session = get_session_factory()()
    try:
        yield PostgresStore(session)
    finally:
        session.close()


def get_query_service(
    store: DocumentStore = Depends(get_store),
    settings: Settings = Depends(get_settings),
) -> QueryService:
    return QueryService(store, settings)


def override_query_service(service: QueryService) -> Callable[..., QueryService]:
    def _factory() -> QueryService:
        return service

    return _factory
