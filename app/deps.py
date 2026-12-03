from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import lru_cache

from fastapi import Depends, Request

from app.config import Settings, get_settings
from app.corpus import load_fixture_corpora
from app.guard import request_ip
from app.rag.cache import CachedAnswer, QueryCache
from app.rag.generate import run_query, stream_query
from app.rag.memory_store import MemoryStore, documents_from_parsed
from app.rag.pg_store import PostgresStore
from app.rag.types import CorpusDocument, DocumentStore, Hit
from app.schemas import Citation, QueryResponse


class QueryService:
    def __init__(
        self, store: DocumentStore, settings: Settings, client_ip: str | None = None
    ) -> None:
        self.store = store
        self.settings = settings
        self.client_ip = client_ip
        self.cache = QueryCache(settings) if isinstance(store, PostgresStore) else None

    def _lookup(self, question: str, source: str) -> tuple[CachedAnswer | None, list[float] | None]:
        if self.cache is None:
            return None, None
        return self.cache.lookup(question, source)

    def query(self, question: str, source: str = "all") -> QueryResponse:
        hit, vec = self._lookup(question, source)
        if hit is not None:
            return QueryResponse(
                answer=hit.answer,
                refused=False,
                citations=[Citation(**c) for c in hit.citations],
                confidence=hit.confidence,
                mode=hit.mode,  # type: ignore[arg-type]
            )
        return run_query(
            self.store,
            question,
            source=source,
            settings=self.settings,
            client_ip=self.client_ip,
            cache=self.cache,
            cache_vec=vec,
        )

    def stream(self, question: str, source: str = "all"):  # type: ignore[no-untyped-def]
        hit, vec = self._lookup(question, source)
        if hit is not None:
            return iter(
                [
                    (
                        "citations",
                        {
                            "citations": hit.citations,
                            "mode": hit.mode,
                            "confidence": hit.confidence,
                        },
                    ),
                    ("token", {"text": hit.answer}),
                    ("done", {"refused": False, "answer": hit.answer}),
                ]
            )
        return stream_query(
            self.store,
            question,
            source=source,
            settings=self.settings,
            client_ip=self.client_ip,
            cache=self.cache,
            cache_vec=vec,
        )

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
    request: Request,
    store: DocumentStore = Depends(get_store),
    settings: Settings = Depends(get_settings),
) -> QueryService:
    return QueryService(store, settings, client_ip=request_ip(request))


def override_query_service(service: QueryService) -> Callable[..., QueryService]:
    def _factory() -> QueryService:
        return service

    return _factory
