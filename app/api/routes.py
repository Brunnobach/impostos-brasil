from __future__ import annotations

import json
from collections.abc import Iterator

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse

from app import __version__
from app.config import get_settings
from app.deps import QueryService, get_query_service
from app.schemas import HealthResponse, ProvisionResponse, QueryRequest, QueryResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["ops"])
def health() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        version=__version__,
        llm_provider=settings.llm_provider,
        embedding_provider=settings.embedding_provider,
        retrieval_mode=settings.retrieval_mode,
    )


@router.post("/api/query", response_model=QueryResponse, tags=["pesquisa"])
def query_api(
    payload: QueryRequest,
    service: QueryService = Depends(get_query_service),
) -> QueryResponse:
    return service.query(payload.question, payload.source)


def _sse(event: str, data: dict) -> str:  # type: ignore[type-arg]
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/api/query/stream", tags=["pesquisa"])
def query_stream_api(
    payload: QueryRequest,
    service: QueryService = Depends(get_query_service),
) -> StreamingResponse:
    gen = service.stream(payload.question, payload.source)
    # Run retrieval now (uses the request-scoped DB session); LLM tokens stream afterwards.
    first = next(gen)

    def events() -> Iterator[str]:
        yield _sse(*first)
        try:
            for event, data in gen:
                yield _sse(event, data)
        except Exception:
            yield _sse("error", {"message": "Falha ao gerar a resposta."})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/api/provisions/{provision_id}", response_model=ProvisionResponse, tags=["pesquisa"])
def get_provision(
    provision_id: int,
    service: QueryService = Depends(get_query_service),
) -> ProvisionResponse:
    doc = service.get_provision(provision_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Dispositivo não encontrado.")
    return ProvisionResponse(
        id=doc.id,
        citation_path=doc.citation_path,
        artigo=doc.artigo,
        paragrafo=doc.paragrafo,
        inciso=doc.inciso,
        alinea=doc.alinea,
        heading=doc.heading,
        body=doc.body,
        status=doc.status,
        official_url=doc.official_url,
        source_code=doc.source_code,
        source_title=doc.source_title,
    )


@router.get("/api/lookup", response_model=list[ProvisionResponse], tags=["pesquisa"])
def lookup_provisions(
    q: str = Query(min_length=2, max_length=200),
    source: str = Query(default="all"),
    service: QueryService = Depends(get_query_service),
) -> list[ProvisionResponse]:
    hits = service.lookup(q, source=source, limit=20)
    return [
        ProvisionResponse(
            id=hit.id,
            citation_path=hit.citation_path,
            artigo=hit.artigo,
            paragrafo=hit.paragrafo,
            inciso=hit.inciso,
            alinea=hit.alinea,
            heading=hit.heading,
            body=hit.body,
            status=hit.status,
            official_url=hit.official_url,
            source_code=hit.source_code,
            source_title=hit.source_title,
        )
        for hit in hits
    ]
