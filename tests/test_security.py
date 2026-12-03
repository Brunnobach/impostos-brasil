from __future__ import annotations

from fastapi.testclient import TestClient

from app.guard import MSG_RATE_GENERAL, resolve_client_ip
from app.rag.tax_context import detect_ufs, is_direct_question
from app.schemas import QUESTION_TOO_LONG
from app.web.routes import safe_url


def test_security_headers(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]


def test_question_too_long_returns_friendly_422(client: TestClient) -> None:
    for path in ("/api/query", "/api/query/stream"):
        response = client.post(path, json={"question": "a" * 601})
        assert response.status_code == 422
        assert response.json()["detail"] == QUESTION_TOO_LONG


def test_body_limit(client: TestClient) -> None:
    response = client.post(
        "/api/query",
        content=b"{" + b"a" * 20_000 + b"}",
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 413


def test_general_rate_limit(client: TestClient) -> None:
    codes = [
        client.get("/sobre", headers={"X-Forwarded-For": "203.0.113.9"}).status_code
        for _ in range(13)
    ]
    assert codes[:12] == [200] * 12
    assert codes[12] == 429
    last = client.get("/sobre", headers={"X-Forwarded-For": "203.0.113.9"})
    assert last.json()["detail"] == MSG_RATE_GENERAL


def test_forwarded_for_only_trusted_from_private_peer() -> None:
    assert resolve_client_ip("172.18.0.5", "198.51.100.7") == "198.51.100.7"
    assert resolve_client_ip("8.8.8.8", "10.0.0.1") == "8.8.8.8"
    assert resolve_client_ip("172.18.0.5", "a, 198.51.100.7") == "198.51.100.7"


def test_safe_url_blocks_non_http_schemes() -> None:
    assert safe_url("https://www.gov.br/x") == "https://www.gov.br/x"
    assert safe_url("javascript:alert(1)") == "#"
    assert safe_url("data:text/html,x") == "#"


def test_xss_in_question_is_escaped(client: TestClient) -> None:
    response = client.post("/ask", data={"question": "<script>alert(1)</script> o que é IBS"})
    assert "<script>alert(1)</script>" not in response.text


def test_detect_ufs_ignores_common_word_para() -> None:
    assert detect_ufs("Qual o ICMS para empresas de SP e MG?") == ["SP", "MG"]
    assert detect_ufs("IPVA do Pará") == ["PA"]


def test_direct_question_rules() -> None:
    assert is_direct_question("ICMS de São Paulo")
    assert not is_direct_question("Compare o ICMS de SP e MG")
    assert not is_direct_question("x" * 201)
