from __future__ import annotations

import re

from app.config import REFUSAL_MESSAGE, Settings, get_settings
from app.rag.llm import get_llm
from app.rag.retrieve import retrieve
from app.rag.types import DocumentStore, Hit, RetrievalResult
from app.schemas import Citation, QueryResponse


def format_context(hits: list[Hit]) -> str:
    blocks: list[str] = []
    for index, hit in enumerate(hits, start=1):
        heading = f" ({hit.heading})" if hit.heading else ""
        blocks.append(f"[{index}] {hit.citation_path}{heading}\n{hit.body}")
    return "\n\n".join(blocks)


def excerpt(text: str, limit: int = 420) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rsplit(" ", 1)[0] + "…"


def should_refuse(retrieval: RetrievalResult, min_confidence: float) -> bool:
    if retrieval.analysis_out_of_scope:
        return True
    if not retrieval.hits:
        return True
    return retrieval.confidence < min_confidence


def citations_from_hits(hits: list[Hit]) -> list[Citation]:
    return [
        Citation(
            index=index,
            id=hit.id,
            citation_path=hit.citation_path,
            excerpt=excerpt(hit.body),
            official_url=hit.official_url,
            source_code=hit.source_code,
            score=round(hit.score, 6),
        )
        for index, hit in enumerate(hits, start=1)
    ]


def ensure_inline_citations(answer: str, hits: list[Hit]) -> str:
    if not hits or re.search(r"\[\d+\]", answer):
        return answer
    markers = " ".join(f"[{index}]" for index in range(1, min(len(hits), 4) + 1))
    return f"{answer.rstrip()} {markers}"


def run_query(
    store: DocumentStore,
    question: str,
    *,
    source: str = "all",
    settings: Settings | None = None,
) -> QueryResponse:
    cfg = settings or get_settings()
    retrieval = retrieve(store, question, source=source, settings=cfg)
    refuse = should_refuse(retrieval, cfg.min_confidence)
    llm = get_llm(cfg)
    context = format_context(retrieval.hits)
    answer = llm.complete(question, context, refuse=refuse)
    refused = refuse or answer.strip().startswith("Não encontrei base legal suficiente")
    if refused:
        return QueryResponse(
            answer=REFUSAL_MESSAGE,
            refused=True,
            citations=[],
            confidence=round(retrieval.confidence, 4),
            mode=retrieval.mode,  # type: ignore[arg-type]
        )
    answer = ensure_inline_citations(answer, retrieval.hits)
    return QueryResponse(
        answer=answer,
        refused=False,
        citations=citations_from_hits(retrieval.hits),
        confidence=round(retrieval.confidence, 4),
        mode=retrieval.mode,  # type: ignore[arg-type]
    )
