from __future__ import annotations

from app.config import Settings, get_settings
from app.rag.embeddings import get_embedder
from app.rag.query import analyze_query, tokenize
from app.rag.rrf import reciprocal_rank_fusion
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
    limit = cfg.retrieval_top_k
    fts_hits = store.search_fts(question, source, limit)
    mode = "fts"
    fused: list[Hit]
    if cfg.embeddings_enabled:
        embedder = get_embedder(cfg)
        query_vec = embedder.embed([question])[0]
        vec_hits = store.search_vector(query_vec, source, limit)
        fused = _fuse(fts_hits, vec_hits, k=cfg.rrf_k)
        mode = "hybrid"
    else:
        fused = fts_hits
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
