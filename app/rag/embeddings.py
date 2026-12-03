from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from typing import Protocol

import httpx

from app.config import Settings, get_settings


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _normalize_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value.lower())
    stripped = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", stripped).strip()


def hashing_embed(texts: list[str], dim: int) -> list[list[float]]:
    """Deterministic bag-of-tokens + char-trigram hashing embeddings (offline/CI)."""
    vectors: list[list[float]] = []
    for text in texts:
        vec = [0.0] * dim
        body = _normalize_text(text)
        tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", body)
        grams: list[str] = list(tokens)
        compact = re.sub(r"[^a-z0-9]+", "", body)
        for i in range(max(len(compact) - 2, 0)):
            grams.append(compact[i : i + 3])
        for gram in grams:
            digest = hashlib.sha256(gram.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[index] += sign
        norm = math.sqrt(sum(value * value for value in vec)) or 1.0
        vectors.append([value / norm for value in vec])
    return vectors


class FakeEmbedder:
    def __init__(self, dim: int) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return hashing_embed(texts, self.dim)


class OpenAICompatibleEmbedder:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        dim: int,
        timeout: float,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.dim = dim
        self.timeout = timeout

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        vectors: list[list[float]] = []
        batch_size = 8
        with httpx.Client(timeout=self.timeout) as client:
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                payload = {"model": self.model, "input": batch}
                response = client.post(
                    f"{self.base_url}/embeddings", headers=headers, json=payload
                )
                response.raise_for_status()
                data = response.json()
                items = sorted(data["data"], key=lambda row: int(row["index"]))
                vectors.extend(list(map(float, row["embedding"])) for row in items)
        if vectors and len(vectors[0]) != self.dim:
            raise ValueError(
                f"Embedding dimension mismatch: API returned {len(vectors[0])}, "
                f"EMBEDDING_DIM={self.dim}"
            )
        return vectors


class DisabledEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("Embeddings are disabled (EMBEDDING_PROVIDER=none).")


def get_embedder(settings: Settings | None = None) -> Embedder:
    cfg = settings or get_settings()
    if cfg.embedding_provider == "none":
        return DisabledEmbedder()
    if cfg.embedding_provider == "fake":
        return FakeEmbedder(cfg.embedding_dim)
    return OpenAICompatibleEmbedder(
        base_url=cfg.resolved_embedding_base_url,
        api_key=cfg.resolved_embedding_api_key,
        model=cfg.resolved_embedding_model,
        dim=cfg.embedding_dim,
        timeout=cfg.embedding_timeout_seconds,
    )
