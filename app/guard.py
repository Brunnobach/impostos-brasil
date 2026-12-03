"""Proteções de borda: rate limit por IP, fila do LLM, limite de body e headers de segurança."""

from __future__ import annotations

import ipaddress
import json
import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

GENERAL_LIMIT = 12  # requisições / minuto / IP
LLM_LIMIT = 3  # chamadas que de fato acionam o LLM / minuto / IP
WINDOW_SECONDS = 60.0
MAX_BODY_BYTES = 16 * 1024
MAX_WAITING = 2

MSG_RATE_GENERAL = (
    "Você fez muitas requisições em pouco tempo. Aguarde cerca de um minuto e tente novamente."
)
MSG_RATE_LLM = (
    "Você já fez várias perguntas que usam o modelo de IA neste minuto. "
    "Aguarde cerca de um minuto e tente novamente."
)
MSG_BUSY = "O servidor está atendendo outras perguntas agora. Tente novamente em alguns segundos."
MSG_TOO_LARGE = "Requisição grande demais."

EXEMPT_PREFIXES = ("/static/", "/health")

SECURITY_HEADERS: dict[bytes, bytes] = {
    b"x-content-type-options": b"nosniff",
    b"x-frame-options": b"DENY",
    b"referrer-policy": b"strict-origin-when-cross-origin",
    b"permissions-policy": b"camera=(), microphone=(), geolocation=(), payment=()",
    b"content-security-policy": (
        b"default-src 'self'; "
        b"script-src 'self' 'unsafe-inline' https://unpkg.com; "
        b"style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        b"font-src 'self' https://fonts.gstatic.com; "
        b"img-src 'self' data:; "
        b"connect-src 'self'; "
        b"object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'"
    ),
}


class GateError(Exception):
    def __init__(self, status: int, message: str, retry_after: int = 30) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.retry_after = retry_after


class SlidingWindowLimiter:
    def __init__(self, limit: int, window: float = WINDOW_SECONDS) -> None:
        self.limit = limit
        self.window = window
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()
        self._last_gc = time.monotonic()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            if now - self._last_gc > 300:
                self._last_gc = now
                for k in [k for k, q in self._hits.items() if not q or now - q[-1] > self.window]:
                    del self._hits[k]
            q = self._hits.setdefault(key, deque())
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.limit:
                return False
            q.append(now)
            return True

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


class LLMGate:
    """1 geração por vez no Ollama, no máximo MAX_WAITING na fila, e LLM_LIMIT/min por IP."""

    def __init__(self, per_ip_limit: int = LLM_LIMIT, max_waiting: int = MAX_WAITING) -> None:
        self.limiter = SlidingWindowLimiter(per_ip_limit)
        self.max_waiting = max_waiting
        self._sem = threading.Semaphore(1)
        self._lock = threading.Lock()
        self._waiting = 0

    @contextmanager
    def slot(self, ip: str) -> Iterator[None]:
        if not self.limiter.allow(ip or "unknown"):
            raise GateError(429, MSG_RATE_LLM, retry_after=60)
        if not self._sem.acquire(blocking=False):
            with self._lock:
                if self._waiting >= self.max_waiting:
                    raise GateError(503, MSG_BUSY, retry_after=10)
                self._waiting += 1
            try:
                self._sem.acquire()
            finally:
                with self._lock:
                    self._waiting -= 1
        try:
            yield
        finally:
            self._sem.release()


llm_gate = LLMGate()
general_limiter = SlidingWindowLimiter(GENERAL_LIMIT)


def resolve_client_ip(peer: str | None, xff: str | None) -> str:
    """IP real: só confia em X-Forwarded-For quando o peer é o proxy local/Docker (rede privada)."""
    peer = peer or "unknown"
    try:
        addr = ipaddress.ip_address(peer)
    except ValueError:
        return peer
    if (addr.is_private or addr.is_loopback) and xff:
        last = xff.split(",")[-1].strip()
        try:
            ipaddress.ip_address(last)
            return last
        except ValueError:
            return peer
    return peer


def request_ip(request: Any) -> str:
    peer = request.client.host if request.client else None
    return resolve_client_ip(peer, request.headers.get("x-forwarded-for"))


class _BodyTooLarge(Exception):
    pass


async def _json_response(
    send: Any, status: int, message: str, retry_after: int | None = None
) -> None:
    body = json.dumps({"detail": message}, ensure_ascii=False).encode()
    headers = [
        (b"content-type", b"application/json; charset=utf-8"),
        (b"content-length", str(len(body)).encode()),
    ]
    if retry_after:
        headers.append((b"retry-after", str(retry_after).encode()))
    headers += list(SECURITY_HEADERS.items())
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


class SecurityMiddleware:
    """ASGI puro: rate limit geral, limite de body e headers de segurança."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:  # type: ignore[type-arg]
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        path = scope.get("path", "")
        peer = (scope.get("client") or (None,))[0]
        ip = resolve_client_ip(peer, headers.get(b"x-forwarded-for", b"").decode("latin-1"))
        if not path.startswith(EXEMPT_PREFIXES) and not general_limiter.allow(ip):
            await _json_response(send, 429, MSG_RATE_GENERAL, 60)
            return
        length = headers.get(b"content-length")
        if length and length.isdigit() and int(length) > MAX_BODY_BYTES:
            await _json_response(send, 413, MSG_TOO_LARGE)
            return
        received = 0
        started = False

        async def limited_receive() -> dict:  # type: ignore[type-arg]
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > MAX_BODY_BYTES:
                    raise _BodyTooLarge
            return message  # type: ignore[no-any-return]

        async def wrapped_send(message: dict) -> None:  # type: ignore[type-arg]
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                existing = {k.lower() for k, _ in message.get("headers", [])}
                extra = [(k, v) for k, v in SECURITY_HEADERS.items() if k not in existing]
                message = {**message, "headers": [*message.get("headers", []), *extra]}
            await send(message)

        try:
            await self.app(scope, limited_receive, wrapped_send)
        except _BodyTooLarge:
            if not started:
                await _json_response(send, 413, MSG_TOO_LARGE)
