from __future__ import annotations

from datetime import date

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import LegalSource, Provision
from app.rag.embeddings import get_embedder
from ingest.parser import ParsedCorpus, SourceMeta


def upsert_source(session: Session, meta: SourceMeta) -> LegalSource:
    source = session.execute(
        select(LegalSource).where(LegalSource.code == meta.code)
    ).scalar_one_or_none()
    published = date.fromisoformat(meta.published_at) if meta.published_at else None
    if source is None:
        source = LegalSource(
            code=meta.code,
            short_citation=meta.short_citation,
            title=meta.title,
            kind=meta.kind,
            year=meta.year,
            number=meta.number,
            official_url=meta.official_url,
            published_at=published,
        )
        session.add(source)
        session.flush()
        return source
    source.short_citation = meta.short_citation
    source.title = meta.title
    source.kind = meta.kind
    source.year = meta.year
    source.number = meta.number
    source.official_url = meta.official_url
    source.published_at = published
    session.flush()
    return source


def persist_corpus(session: Session, parsed: ParsedCorpus) -> int:
    settings = get_settings()
    source = upsert_source(session, parsed.source)
    embedder = get_embedder(settings) if settings.embeddings_enabled else None
    texts = [
        f"{item.citation_path} {item.heading or ''} {item.body}" for item in parsed.provisions
    ]
    vectors: list[list[float] | None]
    if embedder is not None and texts:
        vectors = embedder.embed(texts)  # type: ignore[assignment]
    else:
        vectors = [None] * len(parsed.provisions)

    count = 0
    for draft, vector in zip(parsed.provisions, vectors, strict=True):
        existing = session.execute(
            select(Provision).where(
                Provision.source_id == source.id,
                Provision.citation_path == draft.citation_path,
            )
        ).scalar_one_or_none()
        fields = {
            "livro": draft.livro,
            "titulo": draft.titulo,
            "capitulo": draft.capitulo,
            "secao": draft.secao,
            "subsecao": draft.subsecao,
            "artigo": draft.artigo,
            "paragrafo": draft.paragrafo,
            "inciso": draft.inciso,
            "alinea": draft.alinea,
            "item": draft.item,
            "contexto": draft.contexto,
            "heading": draft.heading,
            "body": draft.body,
            "status": draft.status,
            "official_url": draft.official_url,
            "embedding": vector,
        }
        if existing is None:
            session.add(Provision(source_id=source.id, citation_path=draft.citation_path, **fields))
        else:
            for key, value in fields.items():
                setattr(existing, key, value)
        count += 1
    session.flush()
    _refresh_search_vectors(session, source.id)
    return count


def _refresh_search_vectors(session: Session, source_id: int) -> None:
    # Postgres setweight(tsvector, "char") does not accept VARCHAR binds
    # emitted by SQLAlchemy for Python string literals "A"/"B"/"C".
    session.execute(
        text(
            """
            UPDATE provisions
            SET search_vector =
                setweight(to_tsvector('portuguese', citation_path), 'A') ||
                setweight(to_tsvector('portuguese', coalesce(heading, '')), 'B') ||
                setweight(to_tsvector('portuguese', body), 'C')
            WHERE source_id = :source_id
            """
        ),
        {"source_id": source_id},
    )


def provision_count(session: Session) -> int:
    return int(session.scalar(select(func.count()).select_from(Provision)) or 0)


def database_ready() -> bool:
    from app.db import get_engine

    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
