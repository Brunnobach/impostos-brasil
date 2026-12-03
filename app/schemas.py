from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SourceFilter = Literal["all", "EC-132-2023", "LC-214-2025"]


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    source: SourceFilter = "all"


class Citation(BaseModel):
    index: int
    id: int
    citation_path: str
    excerpt: str
    official_url: str
    source_code: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    refused: bool
    citations: list[Citation]
    confidence: float
    mode: Literal["hybrid", "fts"]


class ProvisionResponse(BaseModel):
    id: int
    citation_path: str
    artigo: str
    paragrafo: str | None
    inciso: str | None
    alinea: str | None
    heading: str | None
    body: str
    status: str
    official_url: str
    source_code: str
    source_title: str


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    llm_provider: str
    embedding_provider: str
    retrieval_mode: Literal["hybrid", "fts"]
