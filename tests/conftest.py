from __future__ import annotations

import os

os.environ.setdefault("SKIP_DB_INIT", "true")
os.environ.setdefault("LLM_PROVIDER", "fake")
os.environ.setdefault("EMBEDDING_PROVIDER", "fake")
os.environ.setdefault("DATABASE_URL", "memory://impostos")
os.environ.setdefault("AUTO_INGEST", "false")
os.environ.setdefault("SUPPORT_URL", "")
os.environ.setdefault("SUPPORT_LABEL", "Apoie o projeto")

import pytest
from fastapi.testclient import TestClient

from app.config import reset_settings_cache
from app.deps import QueryService, get_query_service, memory_store
from app.main import create_app


@pytest.fixture(autouse=True)
def _reset_rate_limits():
    from app.guard import general_limiter, llm_gate

    general_limiter.reset()
    llm_gate.limiter.reset()
    yield


@pytest.fixture
def settings():
    reset_settings_cache()
    from app.config import get_settings

    return get_settings()


@pytest.fixture
def store(settings):
    memory_store.cache_clear()
    return memory_store()


@pytest.fixture
def service(store, settings) -> QueryService:
    return QueryService(store, settings)


@pytest.fixture
def client(service: QueryService) -> TestClient:
    reset_settings_cache()
    app = create_app()
    app.dependency_overrides[get_query_service] = lambda: service
    with TestClient(app) as test_client:
        yield test_client
