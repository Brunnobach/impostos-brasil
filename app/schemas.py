from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

MAX_QUESTION_CHARS = 600
QUESTION_TOO_SHORT = "A pergunta precisa ter pelo menos 3 caracteres."
QUESTION_TOO_LONG = (
    "A pergunta está muito longa (máximo de 600 caracteres). "
    "Para respostas rápidas e precisas, faça consultas objetivas "
    "(por exemplo, um tributo ou estado por vez)."
)

SourceFilter = Literal["all", "EC-132-2023", "LC-214-2025"]


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=MAX_QUESTION_CHARS)
    source: SourceFilter = "all"


class Citation(BaseModel):
    index: int
    id: int
    citation_path: str
    excerpt: str
    official_url: str
    source_code: str
    score: float
    kind: Literal["provision", "tax_rate"] = "provision"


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
