from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class Hit:
    id: int
    citation_path: str
    body: str
    official_url: str
    source_code: str
    heading: str | None = None
    artigo: str = ""
    paragrafo: str | None = None
    inciso: str | None = None
    alinea: str | None = None
    status: str = "vigente"
    source_title: str = ""
    score: float = 0.0
    fts_rank: float = 0.0
    vector_score: float = 0.0
    kind: str = "provision"


@dataclass
class RetrievalResult:
    hits: list[Hit]
    mode: str
    confidence: float
    analysis_out_of_scope: bool = False
    fast_ok: bool = True


@dataclass
class CorpusDocument:
    id: int
    source_code: str
    source_title: str
    citation_path: str
    artigo: str
    body: str
    official_url: str
    heading: str | None = None
    paragrafo: str | None = None
    inciso: str | None = None
    alinea: str | None = None
    status: str = "vigente"
    embedding: list[float] | None = None


class DocumentStore(Protocol):
    def search_fts(self, query: str, source: str, limit: int) -> list[Hit]: ...

    def search_vector(self, embedding: list[float], source: str, limit: int) -> list[Hit]: ...

    def get_provision(self, provision_id: int) -> CorpusDocument | None: ...

    def lookup(self, query: str, source: str, limit: int) -> list[Hit]: ...

    def count(self) -> int: ...
