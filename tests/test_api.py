from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["llm_provider"] == "fake"
    assert payload["retrieval_mode"] in {"hybrid", "fts"}


def test_index(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "Impostos Brasil" in response.text
    assert "não substitui orientação jurídica ou contábil" in response.text


def test_query_api_in_scope(client: TestClient) -> None:
    response = client.post("/api/query", json={"question": "O que é o IBS?", "source": "all"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["refused"] is False
    assert payload["citations"]
    assert "[" in payload["answer"]


def test_query_api_refusal(client: TestClient) -> None:
    response = client.post(
        "/api/query",
        json={"question": "Qual o prazo para registro de marca no INPI?", "source": "all"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["refused"] is True
    assert payload["citations"] == []


def test_provision_endpoint(client: TestClient) -> None:
    lookup = client.get("/api/lookup", params={"q": "Art. 31"})
    assert lookup.status_code == 200
    rows = lookup.json()
    assert rows
    provision_id = rows[0]["id"]
    response = client.get(f"/api/provisions/{provision_id}")
    assert response.status_code == 200
    body = response.json()
    assert "Art. 31" in body["citation_path"]
    assert body["official_url"].startswith("https://www.planalto.gov.br/")


def test_missing_provision(client: TestClient) -> None:
    response = client.get("/api/provisions/999999")
    assert response.status_code == 404


def test_openapi_docs_disabled_in_public_app(client: TestClient) -> None:
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


def test_memory_mode_does_not_open_sqlalchemy(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.config import reset_settings_cache
    from app.main import create_app

    monkeypatch.setenv("SKIP_DB_INIT", "true")
    monkeypatch.setenv("DATABASE_URL", "memory://impostos")
    reset_settings_cache()
    with TestClient(create_app()) as local_client:
        assert local_client.get("/consultar").status_code == 200
        payload = local_client.post(
            "/api/query", json={"question": "O que é o IBS?", "source": "all"}
        )
        assert payload.status_code == 200
        assert payload.json()["refused"] is False
