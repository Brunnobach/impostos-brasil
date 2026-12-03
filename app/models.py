from __future__ import annotations

from datetime import date, datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import Date, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.config import get_settings


class Base(DeclarativeBase):
    pass


class LegalSource(Base):
    __tablename__ = "legal_sources"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(40), unique=True, index=True)
    short_citation: Mapped[str] = mapped_column(String(40))
    title: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(String(40))
    year: Mapped[int] = mapped_column(Integer)
    number: Mapped[int] = mapped_column(Integer)
    official_url: Mapped[str] = mapped_column(Text)
    published_at: Mapped[date | None] = mapped_column(Date, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    provisions: Mapped[list[Provision]] = relationship(back_populates="source")


class Provision(Base):
    __tablename__ = "provisions"
    __table_args__ = (
        UniqueConstraint("source_id", "citation_path", name="uq_provision_citation"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("legal_sources.id"), index=True)
    citation_path: Mapped[str] = mapped_column(Text, index=True)
    livro: Mapped[str | None] = mapped_column(Text, nullable=True)
    titulo: Mapped[str | None] = mapped_column(Text, nullable=True)
    capitulo: Mapped[str | None] = mapped_column(Text, nullable=True)
    secao: Mapped[str | None] = mapped_column(Text, nullable=True)
    subsecao: Mapped[str | None] = mapped_column(Text, nullable=True)
    artigo: Mapped[str] = mapped_column(String(32), index=True)
    paragrafo: Mapped[str | None] = mapped_column(String(32), nullable=True)
    inciso: Mapped[str | None] = mapped_column(String(16), nullable=True)
    alinea: Mapped[str | None] = mapped_column(String(8), nullable=True)
    item: Mapped[str | None] = mapped_column(String(8), nullable=True)
    contexto: Mapped[str | None] = mapped_column(String(32), nullable=True)
    heading: Mapped[str | None] = mapped_column(Text, nullable=True)
    body: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(32), default="vigente")
    effective_from: Mapped[date | None] = mapped_column(Date, nullable=True)
    official_url: Mapped[str] = mapped_column(Text)
    search_vector: Mapped[object | None] = mapped_column(TSVECTOR, nullable=True)
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(get_settings().embedding_dim), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    source: Mapped[LegalSource] = relationship(back_populates="provisions")
