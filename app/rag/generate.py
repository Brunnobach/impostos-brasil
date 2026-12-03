from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import nullcontext
from typing import Any

import httpx

from app.config import REFUSAL_MESSAGE, Settings, get_settings
from app.guard import llm_gate
from app.rag.cache import QueryCache
from app.rag.llm import get_llm
from app.rag.query import tokenize
from app.rag.retrieve import retrieve
from app.rag.types import DocumentStore, Hit, RetrievalResult
from app.schemas import Citation, QueryResponse

LLM_MAX_HITS = 5
LLM_MAX_CHARS = 700


LLM_MAX_HITS_TAX = 18
LLM_MAX_CHARS_TAX = 420


def _balance_key(hit: Hit) -> str:
    """Grupo de balanceamento: Federal, Estadual [UF], Municipal [local]."""
    sphere, _, rest = hit.citation_path.partition(" · ")
    tag = re.search(r"\[([^\]]+)\]", rest.split(" — ")[0])
    return f"{sphere}|{tag.group(1) if tag else ''}"


def llm_hits(hits: list[Hit]) -> list[Hit]:
    tax = [h for h in hits if h.kind == "tax_rate"]
    if not tax:
        return hits[:LLM_MAX_HITS]
    # revezamento entre esfera/UF para que nenhum grupo sufoque os outros
    groups: dict[str, list[Hit]] = {}
    for hit in tax:
        groups.setdefault(_balance_key(hit), []).append(hit)
    order = sorted(
        groups,
        key=lambda k: (
            ("Federal", "Estadual", "Municipal").index(k.split("|")[0])
            if k.split("|")[0] in ("Federal", "Estadual", "Municipal")
            else 3,
            k,
        ),
    )
    chosen: list[Hit] = []
    limit = LLM_MAX_HITS_TAX
    others = [h for h in hits if h.kind != "tax_rate"][:2]
    limit -= len(others)
    while len(chosen) < limit and any(groups.values()):
        for key in order:
            if groups[key] and len(chosen) < limit:
                chosen.append(groups[key].pop(0))
    chosen.sort(key=lambda h: order.index(_balance_key(h)))
    return [*chosen, *others]


def format_context(hits: list[Hit], max_chars: int = LLM_MAX_CHARS) -> str:
    blocks: list[str] = []
    for index, hit in enumerate(hits, start=1):
        heading = f" ({hit.heading})" if hit.heading else ""
        if hit.kind == "tax_rate":
            blocks.append(
                f"[{index}] {hit.citation_path}\n{excerpt(hit.body, LLM_MAX_CHARS_TAX)}\n"
                f"Fonte: {hit.official_url}"
            )
            continue
        blocks.append(f"[{index}] {hit.citation_path}{heading}\n{excerpt(hit.body, max_chars)}")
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
            kind=hit.kind,  # type: ignore[arg-type]
        )
        for index, hit in enumerate(hits, start=1)
    ]


def strip_appended_refusal(answer: str) -> str:
    """Remove a frase de recusa se o modelo a anexou depois de uma resposta válida."""
    marker = "Não encontrei base legal suficiente"
    stripped = answer.strip()
    if stripped.startswith(marker):
        return answer
    idx = stripped.find(marker)
    if idx > 80:
        return stripped[:idx].rstrip()
    return answer


def ensure_inline_citations(answer: str, hits: list[Hit]) -> str:
    if not hits or re.search(r"\[\d+\]", answer):
        return answer
    markers = " ".join(f"[{index}]" for index in range(1, min(len(hits), 4) + 1))
    return f"{answer.rstrip()} {markers}"


def _has_tax_hits(hits: list[Hit]) -> bool:
    return any(hit.kind == "tax_rate" for hit in hits)


def _is_practical_tax_query(hits: list[Hit], fast_ok: bool = True) -> bool:
    """Consulta curta e direta de alíquotas: responde dos trechos oficiais, sem o LLM."""
    if not fast_ok:
        return False
    tax = [hit for hit in hits if hit.kind == "tax_rate"]
    provisions = [hit for hit in hits if hit.kind != "tax_rate"]
    return bool(tax) and len(tax) >= len(provisions)


def deterministic_tax_answer(hits: list[Hit], question: str = "") -> str:
    """Resposta organizada por esfera, só com os trechos recuperados (sem LLM)."""
    sections: dict[str, list[str]] = {"Federal": [], "Estadual": [], "Municipal": []}
    blob = " ".join(hit.citation_path + " " + hit.body for hit in hits)
    for index, hit in enumerate(hits, start=1):
        if hit.kind != "tax_rate":
            continue
        sphere, _, rest = hit.citation_path.partition(" · ")
        sections.setdefault(sphere, []).append(f"- {rest}: {hit.body} [{index}]")
    intro = (
        "Estes são os impostos e alíquotas vigentes em 2026 encontrados nas fontes oficiais, "
        "organizados por esfera."
    )
    q_tokens = tokenize(question)
    eng_q = bool(q_tokens & {"engenharia", "engenheiro", "engenheira", "arquitetura", "obras"})
    fator_q = "fator" in q_tokens and "r" in q_tokens
    if (eng_q or fator_q) and ("Fator R" in blob or "Anexo III" in blob):
        intro += (
            " No Simples Nacional, o ISS (e o ICMS, se houver) já entra no DAS. "
            "Serviços de engenharia usam o Anexo III se o Fator R (folha de salários ÷ receita "
            "bruta nos últimos 12 meses) for de 28% ou mais, ou o Anexo V se for menor; "
            "obras de construção seguem o Anexo IV. Fora do Simples (Lucro Presumido ou Real), "
            "IRPJ, CSLL, PIS, COFINS e o ISS municipal são recolhidos em separado."
        )
    if eng_q and ("não ICMS" in blob or "nao ICMS" in blob):
        intro += (
            " A prestação pura de serviços de engenharia paga ISS ao município e não ICMS; "
            "o ICMS só aparece se a empresa vender ou fornecer mercadorias."
        )
    parts = [intro]
    for sphere in ("Federal", "Estadual", "Municipal"):
        if sections.get(sphere):
            parts.append(f"\n**{sphere}**\n" + "\n".join(sections[sphere]))
    rows = []
    for index, hit in enumerate(hits, start=1):
        if hit.kind != "tax_rate":
            continue
        sphere, _, rest = hit.citation_path.partition(" · ")
        rule = excerpt(hit.body.split(" (Base:")[0], 140).replace("|", "/")
        rows.append(f"| {sphere} | {rest.replace('|', '/')} | {rule} | [{index}] |")
    if rows:
        parts.append(
            "\n### Resumo rápido (TL;DR)\n\n"
            "| Esfera | Imposto / Regime | Alíquota / Regra | Fonte |\n"
            "| --- | --- | --- | --- |\n" + "\n".join(rows)
        )
    parts.append(
        "\nO enquadramento exato (regime tributário, Fator R, atividade) depende do caso; "
        "confirme com um contador. Esta ferramenta é informativa e não substitui orientação "
        "jurídica ou contábil."
    )
    return "\n".join(parts)


def _gate(client_ip: str | None, refuse: bool = False):  # type: ignore[no-untyped-def]
    """Fila/limite do LLM; só vale para chamadas que de fato acionam o modelo."""
    if client_ip is None or refuse:
        return nullcontext()
    return llm_gate.slot(client_ip)


def run_query(
    store: DocumentStore,
    question: str,
    *,
    source: str = "all",
    settings: Settings | None = None,
    client_ip: str | None = None,
    cache: QueryCache | None = None,
    cache_vec: list[float] | None = None,
) -> QueryResponse:
    cfg = settings or get_settings()
    retrieval = retrieve(store, question, source=source, settings=cfg)
    refuse = should_refuse(retrieval, cfg.min_confidence)
    # Perguntas práticas de alíquotas: responde em segundos a partir das fontes oficiais.
    # O 4B local em CPU leva 6–10 min nesses contextos longos e costuma estourar timeout.
    if not refuse and _is_practical_tax_query(retrieval.hits, retrieval.fast_ok):
        answer = strip_appended_refusal(deterministic_tax_answer(retrieval.hits, question))
        answer = ensure_inline_citations(answer, retrieval.hits)
        return QueryResponse(
            answer=answer,
            refused=False,
            citations=citations_from_hits(retrieval.hits),
            confidence=round(retrieval.confidence, 4),
            mode=retrieval.mode,  # type: ignore[arg-type]
        )
    llm = get_llm(cfg)
    retrieval.hits[:] = llm_hits(retrieval.hits)
    context = format_context(retrieval.hits)
    used_llm = True
    try:
        with _gate(client_ip, refuse):
            answer = llm.complete(question, context, refuse=refuse)
    except httpx.HTTPError:
        if refuse or not _has_tax_hits(retrieval.hits):
            raise
        answer = deterministic_tax_answer(retrieval.hits, question)
        used_llm = False
    refused = refuse or answer.strip().startswith("Não encontrei base legal suficiente")
    if refused:
        return QueryResponse(
            answer=REFUSAL_MESSAGE,
            refused=True,
            citations=[],
            confidence=round(retrieval.confidence, 4),
            mode=retrieval.mode,  # type: ignore[arg-type]
        )
    answer = strip_appended_refusal(answer)
    answer = ensure_inline_citations(answer, retrieval.hits)
    response = QueryResponse(
        answer=answer,
        refused=False,
        citations=citations_from_hits(retrieval.hits),
        confidence=round(retrieval.confidence, 4),
        mode=retrieval.mode,  # type: ignore[arg-type]
    )
    if cache is not None and used_llm:
        cache.store(
            question,
            source,
            cache_vec,
            answer=response.answer,
            citations=[c.model_dump() for c in response.citations],
            mode=response.mode,
            confidence=response.confidence,
        )
    return response


def stream_query(
    store: DocumentStore,
    question: str,
    *,
    source: str = "all",
    settings: Settings | None = None,
    client_ip: str | None = None,
    cache: QueryCache | None = None,
    cache_vec: list[float] | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield (event, data) pairs: citations, token..., done."""
    cfg = settings or get_settings()
    retrieval = retrieve(store, question, source=source, settings=cfg)
    refuse = should_refuse(retrieval, cfg.min_confidence)
    conf = round(retrieval.confidence, 4)
    if refuse:
        yield "citations", {"citations": [], "mode": retrieval.mode, "confidence": conf}
        yield "token", {"text": REFUSAL_MESSAGE}
        yield "done", {"refused": True, "answer": REFUSAL_MESSAGE}
        return
    if _is_practical_tax_query(retrieval.hits, retrieval.fast_ok):
        answer = ensure_inline_citations(
            strip_appended_refusal(deterministic_tax_answer(retrieval.hits, question)),
            retrieval.hits,
        )
        cites = citations_from_hits(retrieval.hits)
        yield (
            "citations",
            {
                "citations": [c.model_dump() for c in cites],
                "mode": retrieval.mode,
                "confidence": conf,
            },
        )
        yield "token", {"text": answer}
        yield "done", {"refused": False, "answer": answer}
        return
    hits = llm_hits(retrieval.hits)
    cites = citations_from_hits(hits)
    llm = get_llm(cfg)
    parts: list[str] = []
    used_llm = True
    # O slot é pedido antes do 1º evento: 429/503 saem como HTTP de verdade.
    with _gate(client_ip):
        yield (
            "citations",
            {
                "citations": [c.model_dump() for c in cites],
                "mode": retrieval.mode,
                "confidence": conf,
            },
        )
        try:
            for token in llm.stream(question, format_context(hits)):
                parts.append(token)
                yield "token", {"text": token}
        except httpx.HTTPError:
            if parts or not _has_tax_hits(hits):
                yield "error", {"message": "Falha ao consultar o modelo. Tente novamente."}
                return
            fallback = deterministic_tax_answer(hits, question)
            parts.append(fallback)
            used_llm = False
            yield "token", {"text": fallback}
    answer = "".join(parts).strip()
    refused = answer.startswith("Não encontrei base legal suficiente")
    if cache is not None and used_llm and not refused:
        cache.store(
            question,
            source,
            cache_vec,
            answer=answer,
            citations=[c.model_dump() for c in cites],
            mode=retrieval.mode,
            confidence=conf,
        )
    yield "done", {"refused": refused, "answer": answer}
