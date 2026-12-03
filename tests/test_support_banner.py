from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.config import reset_settings_cache
from app.deps import QueryService, get_query_service, memory_store
from app.main import create_app


def _client_with_env(monkeypatch: pytest.MonkeyPatch, **env: str) -> TestClient:
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    reset_settings_cache()
    from app.config import get_settings

    settings = get_settings()
    service = QueryService(memory_store(), settings)
    app = create_app()
    app.dependency_overrides[get_query_service] = lambda: service
    return TestClient(app)


def test_banner_hidden_when_support_url_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client_with_env(monkeypatch, SUPPORT_URL="")
    response = client.get("/")
    assert response.status_code == 200
    assert 'data-testid="support-banner"' not in response.text
    assert "Apoie o projeto" not in response.text


def test_banner_shown_when_support_url_set(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client_with_env(
        monkeypatch,
        SUPPORT_URL="https://github.com/sponsors/Brunnobach",
        SUPPORT_LABEL="Apoie o projeto",
    )
    response = client.get("/")
    assert response.status_code == 200
    assert 'data-testid="support-banner"' in response.text
    assert "Apoie o projeto" in response.text
    assert "gratuito e de código aberto" in response.text
    assert 'href="https://github.com/sponsors/Brunnobach"' in response.text
    assert 'target="_blank"' in response.text
    assert 'rel="noopener noreferrer"' in response.text
    about = client.get("/sobre")
    assert 'data-testid="support-banner"' in about.text
