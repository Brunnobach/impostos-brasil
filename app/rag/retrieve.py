from __future__ import annotations

import re

from app.config import Settings, get_settings
from app.rag.embeddings import get_embedder
from app.rag.query import analyze_query, strip_accents, tokenize
from app.rag.rrf import reciprocal_rank_fusion
from app.rag.tax_context import TaxIntent, detect_intent, retrieve_tax_hits
from app.rag.types import DocumentStore, Hit, RetrievalResult


def retrieve(
    store: DocumentStore,
    question: str,
    *,
    source: str = "all",
    settings: Settings | None = None,
) -> RetrievalResult:
    cfg = settings or get_settings()
    analysis = analyze_query(question)
    municipalities = store.tax_municipalities() if hasattr(store, "tax_municipalities") else []
    intent = detect_intent(question, municipalities)
    if intent.practical and hasattr(store, "search_tax_fts"):
        return _retrieve_practical(store, question, intent, source, cfg)
    limit = cfg.retrieval_top_k
    candidate_limit = max(limit * 4, 32)
    fts_hits = store.search_fts(question, source, candidate_limit)
    mode = "fts"
    fused: list[Hit]
    if cfg.embeddings_enabled:
        embedder = get_embedder(cfg)
        query_vec = embedder.embed([question])[0]
        vec_hits = store.search_vector(query_vec, source, candidate_limit)
        fused = _fuse(fts_hits, vec_hits, k=cfg.rrf_k)
        mode = "hybrid"
    else:
        fused = fts_hits
    fused = _inject_definitional(store, question, source, fused)
    fused = _boost_definitional(question, fused)
    fused = fused[:limit]
    confidence = _confidence(question, fused, mode=mode, rrf_k=cfg.rrf_k)
    if analysis.out_of_scope and not analysis.in_scope:
        confidence = min(confidence, 0.05)
    return RetrievalResult(
        hits=fused,
        mode=mode,
        confidence=confidence,
        analysis_out_of_scope=analysis.out_of_scope and not analysis.in_scope,
    )


_DEFINITIONAL_MARKERS = (
    "o que e",
    "o que significa",
    "qual a diferenca",
    "quais sao",
    "o que sao",
    "o que eh",
)


_ART1_PATH = re.compile(r"art\.\s*1[ºo](?=,|$|\s)", re.IGNORECASE)


def _is_definitional(question: str) -> bool:
    lowered = strip_accents(question).lower()
    return any(marker in lowered for marker in _DEFINITIONAL_MARKERS)


def _wanted_definitional_path(path: str) -> bool:
    normalized = path.replace("º", "o")
    return (
        normalized == "LC 214/2025, Art. 1o"
        or normalized.startswith("LC 214/2025, Art. 1o,")
        or normalized == "LC 214/2025, Art. 4o"
    )


def _inject_definitional(
    store: DocumentStore,
    question: str,
    source: str,
    hits: list[Hit],
) -> list[Hit]:
    """Guarantee instituting/defining articles enter the candidate list."""
    if not _is_definitional(question) or source not in {"all", "", "LC-214-2025"}:
        return hits
    fetcher = getattr(store, "fetch_defining_provisions", None)
    if fetcher is None:
        return hits
    by_id = {hit.id: hit for hit in hits}
    for hit in fetcher("LC-214-2025"):
        if hit.id not in by_id:
            hit.score = max(float(hit.score or 0.0), 0.5)
            by_id[hit.id] = hit
        else:
            by_id[hit.id].score = max(float(by_id[hit.id].score or 0.0), 0.5)
    return list(by_id.values())


def _boost_definitional(question: str, hits: list[Hit]) -> list[Hit]:
    lowered = strip_accents(question).lower()
    if not any(marker in lowered for marker in _DEFINITIONAL_MARKERS):
        return hits
    for hit in hits:
        path = strip_accents(hit.citation_path or "").lower()
        blob = strip_accents(
            " ".join(filter(None, [hit.citation_path, hit.heading, hit.body]))
        ).lower()
        bonus = 0.0
        if _ART1_PATH.search(path):
            bonus += 0.45
        if "imposto sobre bens e servicos" in blob:
            bonus += 0.35
        if "contribuicao social sobre bens e servicos" in blob:
            bonus += 0.35
        if bonus:
            hit.score = float(hit.score or 0.0) + bonus
    hits.sort(key=lambda hit: hit.score, reverse=True)
    return hits


def _fuse(fts_hits: list[Hit], vec_hits: list[Hit], *, k: int) -> list[Hit]:
    by_id: dict[int, Hit] = {hit.id: hit for hit in fts_hits}
    for hit in vec_hits:
        existing = by_id.get(hit.id)
        if existing is None:
            by_id[hit.id] = hit
        else:
            existing.vector_score = hit.vector_score
    fts_ids = [hit.id for hit in fts_hits]
    vec_ids = [hit.id for hit in vec_hits]
    ranked = reciprocal_rank_fusion([fts_ids, vec_ids], k=k)
    fused: list[Hit] = []
    for doc_id, score in ranked:
        hit = by_id[doc_id]
        hit.score = score
        fused.append(hit)
    return fused


def _confidence(
    question: str,
    hits: list[Hit],
    *,
    mode: str,
    rrf_k: int,
) -> float:
    if not hits:
        return 0.0
    top = hits[0]
    q_tokens = tokenize(question)
    overlap = 0.0
    if q_tokens:
        overlap = len(q_tokens & tokenize(top.citation_path + " " + top.body)) / len(q_tokens)
    if mode == "hybrid":
        # Two rank-1 lists yield 2/(k+1). Normalize to ~1.0.
        rrf_norm = top.score * (rrf_k + 1) / 2.0
        base = max(rrf_norm, top.fts_rank, top.vector_score)
    else:
        base = max(top.fts_rank, top.score)
    return max(0.0, min(1.0, 0.55 * min(base, 1.0) + 0.45 * overlap))


def _retrieve_practical(
    store: DocumentStore,
    question: str,
    intent: TaxIntent,
    source: str,
    cfg: Settings,
) -> RetrievalResult:
    """Pergunta prática (empresa, regime, esfera, UF/município): tax_rates + provisions."""
    tax_hits = retrieve_tax_hits(store, question, intent, cfg)
    provisions: list[Hit] = []
    if intent.reform:
        base = retrieve_provisions_only(store, question, source, cfg)
        provisions = base[:2]
    hits = [*tax_hits, *provisions]
    mode = "hybrid" if cfg.embeddings_enabled else "fts"
    confidence = 0.8 if len(tax_hits) >= 3 else (0.5 if tax_hits else 0.0)
    if not intent.fast_ok:
        # pergunta ampla/analítica: a base cobre só parte do assunto; não exibe confiança alta
        confidence = min(confidence, 0.55)
    if len(intent.ufs) > 1:
        covered = {
            h.citation_path.split(" · ")[1].split("[")[1].split("]")[0]
            for h in tax_hits
            if h.citation_path.startswith("Estadual") and "[" in h.citation_path
        }
        if any(uf not in covered for uf in intent.ufs):
            confidence = min(confidence, 0.4)
    return RetrievalResult(
        hits=hits,
        mode=mode,
        confidence=confidence,
        analysis_out_of_scope=False,
        fast_ok=intent.fast_ok,
    )


def retrieve_provisions_only(
    store: DocumentStore, question: str, source: str, cfg: Settings
) -> list[Hit]:
    limit = cfg.retrieval_top_k
    candidate_limit = max(limit * 4, 32)
    fts_hits = store.search_fts(question, source, candidate_limit)
    if cfg.embeddings_enabled:
        query_vec = get_embedder(cfg).embed([question])[0]
        vec_hits = store.search_vector(query_vec, source, candidate_limit)
        return _fuse(fts_hits, vec_hits, k=cfg.rrf_k)[:limit]
    return fts_hits[:limit]
