"""Cache exato + semântico de respostas do LLM (tabela ``query_cache`` no Postgres)."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from sqlalchemy import text

from app.config import Settings
from app.rag.embeddings import get_embedder
from app.rag.query import strip_accents

logger = logging.getLogger(__name__)

SEMANTIC_THRESHOLD = 0.93
CACHE_DIM = 1024
MAX_AGE = "30 days"

DDL = [
    """
    CREATE TABLE IF NOT EXISTS query_cache (
        id SERIAL PRIMARY KEY,
        question_norm TEXT NOT NULL,
        scope_filter TEXT NOT NULL DEFAULT 'all',
        embedding vector(1024),
        answer TEXT NOT NULL,
        citations_json JSONB NOT NULL,
        mode TEXT NOT NULL,
        confidence DOUBLE PRECISION NOT NULL,
        refused BOOLEAN NOT NULL DEFAULT FALSE,
        hit_count INTEGER NOT NULL DEFAULT 0,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        last_hit_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_query_cache_question "
    "ON query_cache (question_norm, scope_filter)",
    "CREATE INDEX IF NOT EXISTS ix_query_cache_embedding ON query_cache "
    "USING hnsw (embedding vector_cosine_ops)",
]


def normalize_question(question: str) -> str:
    value = strip_accents(question).lower()
    value = re.sub(r"[^a-z0-9\s]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


@dataclass
class CachedAnswer:
    answer: str
    citations: list[dict[str, Any]]
    mode: str
    confidence: float
    kind: str  # "exact" | "semantic"


def ensure_cache_table() -> None:
    from app.db import get_engine

    with get_engine().begin() as conn:
        for stmt in DDL:
            conn.execute(text(stmt))


class QueryCache:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    def enabled(self) -> bool:
        s = self.settings
        return not s.skip_db_init and s.database_url.startswith("postgresql")

    @property
    def semantic_enabled(self) -> bool:
        return self.settings.embeddings_enabled and self.settings.embedding_dim == CACHE_DIM

    def _embed(self, question: str) -> list[float] | None:
        if not self.semantic_enabled:
            return None
        try:
            vec = get_embedder(self.settings).embed([question])[0]
        except Exception:  # noqa: BLE001 - cache nunca derruba a consulta
            logger.warning("Embedding indisponível para o cache; seguindo sem cache semântico")
            return None
        return vec if len(vec) == CACHE_DIM else None

    def lookup(self, question: str, scope: str) -> tuple[CachedAnswer | None, list[float] | None]:
        """Retorna (hit, embedding da pergunta quando calculado)."""
        if not self.enabled:
            return None, None
        from app.db import get_session_factory

        norm = normalize_question(question)
        vec: list[float] | None = None
        session = get_session_factory()()
        try:
            row = session.execute(
                text(
                    "SELECT id, answer, citations_json, mode, confidence FROM query_cache "
                    "WHERE question_norm = :q AND scope_filter = :s AND refused = FALSE "
                    f"AND created_at > NOW() - INTERVAL '{MAX_AGE}' "
                    "ORDER BY last_hit_at DESC LIMIT 1"
                ),
                {"q": norm, "s": scope},
            ).first()
            kind = "exact"
            if row is None:
                vec = self._embed(question)
                if vec is not None:
                    row = session.execute(
                        text(
                            "SELECT id, answer, citations_json, mode, confidence, "
                            "1 - (embedding <=> CAST(:e AS vector)) AS sim FROM query_cache "
                            "WHERE embedding IS NOT NULL AND scope_filter = :s "
                            "AND refused = FALSE "
                            f"AND created_at > NOW() - INTERVAL '{MAX_AGE}' "
                            "ORDER BY embedding <=> CAST(:e AS vector) LIMIT 1"
                        ),
                        {"e": str(vec), "s": scope},
                    ).first()
                    if row is not None and float(row.sim) < SEMANTIC_THRESHOLD:
                        row = None
                    kind = "semantic"
            if row is None:
                return None, vec
            session.execute(
                text(
                    "UPDATE query_cache SET hit_count = hit_count + 1, last_hit_at = NOW() "
                    "WHERE id = :i"
                ),
                {"i": row.id},
            )
            session.commit()
            cites = row.citations_json
            if isinstance(cites, str):
                cites = json.loads(cites)
            return (
                CachedAnswer(row.answer, list(cites), row.mode, float(row.confidence), kind),
                vec,
            )
        except Exception:  # noqa: BLE001
            session.rollback()
            logger.exception("Falha ao consultar query_cache")
            return None, vec
        finally:
            session.close()

    def store(
        self,
        question: str,
        scope: str,
        vec: list[float] | None,
        *,
        answer: str,
        citations: list[dict[str, Any]],
        mode: str,
        confidence: float,
    ) -> None:
        if not self.enabled or not answer.strip():
            return
        from app.db import get_session_factory

        norm = normalize_question(question)
        if vec is None:
            vec = self._embed(question)
        session = get_session_factory()()
        try:
            exists = session.execute(
                text(
                    "SELECT 1 FROM query_cache "
                    "WHERE question_norm = :q AND scope_filter = :s LIMIT 1"
                ),
                {"q": norm, "s": scope},
            ).first()
            if exists:
                return
            session.execute(
                text(
                    "INSERT INTO query_cache (question_norm, scope_filter, embedding, answer, "
                    "citations_json, mode, confidence, refused) VALUES (:q, :s, "
                    "CAST(:e AS vector), :a, CAST(:c AS jsonb), :m, :f, FALSE)"
                ),
                {
                    "q": norm,
                    "s": scope,
                    "e": str(vec) if vec is not None else None,
                    "a": answer,
                    "c": json.dumps(citations, ensure_ascii=False),
                    "m": mode,
                    "f": confidence,
                },
            )
            session.commit()
        except Exception:  # noqa: BLE001
            session.rollback()
            logger.exception("Falha ao gravar query_cache")
        finally:
            session.close()
