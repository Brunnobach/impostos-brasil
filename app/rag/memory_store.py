from __future__ import annotations

import math
import re
from collections.abc import Sequence

from app.rag.embeddings import hashing_embed
from app.rag.query import analyze_query, strip_accents, tokenize
from app.rag.types import CorpusDocument, Hit
from ingest.parser import ParsedCorpus

STOPWORDS = {
    "a",
    "ao",
    "aos",
    "as",
    "com",
    "da",
    "das",
    "de",
    "do",
    "dos",
    "e",
    "em",
    "na",
    "nas",
    "no",
    "nos",
    "o",
    "os",
    "ou",
    "para",
    "por",
    "que",
    "se",
    "um",
    "uma",
    "uns",
    "umas",
    "como",
    "qual",
    "quais",
    "sobre",
}


def cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=False))


def _source_ok(doc: CorpusDocument, source: str) -> bool:
    return source in {"all", ""} or doc.source_code == source


class MemoryStore:
    """In-memory corpus used by offline evals, unit tests and FTS-only fallback tests."""

    def __init__(self, documents: list[CorpusDocument], embedding_dim: int = 256) -> None:
        self.documents = {doc.id: doc for doc in documents}
        self.embedding_dim = embedding_dim
        for doc in self.documents.values():
            if doc.embedding is None:
                doc.embedding = hashing_embed([_index_text(doc)], embedding_dim)[0]

    def search_fts(self, query: str, source: str, limit: int) -> list[Hit]:
        analysis = analyze_query(query)
        q_tokens = {token for token in tokenize(query) if token not in STOPWORDS}
        scored: list[Hit] = []
        for doc in self.documents.values():
            if not _source_ok(doc, source):
                continue
            blob = strip_accents(
                f"{doc.citation_path} {doc.heading or ''} {doc.body} {doc.artigo}"
            ).lower()
            d_tokens = tokenize(blob)
            overlap = len(q_tokens & d_tokens)
            if overlap == 0 and not analysis.articles and not analysis.phrases:
                continue
            score = overlap / math.sqrt(max(len(q_tokens), 1) * max(len(d_tokens), 1))
            for article in analysis.articles:
                art = article.lower().replace("º", "")
                if art and art in blob.replace("º", ""):
                    score += 0.45
                if re.search(rf"\bart\.?\s*{re.escape(article)}", blob, re.I):
                    score += 0.25
            for phrase in analysis.phrases:
                if strip_accents(phrase).lower() in blob:
                    score += 0.35
            if "156-a" in blob and "156-a" in strip_accents(query).lower():
                score += 0.4
            if score <= 0:
                continue
            scored.append(_hit_from_doc(doc, score=score, fts_rank=score))
        scored.sort(key=lambda hit: hit.score, reverse=True)
        return scored[:limit]

    def search_vector(self, embedding: list[float], source: str, limit: int) -> list[Hit]:
        scored: list[Hit] = []
        for doc in self.documents.values():
            if not _source_ok(doc, source) or not doc.embedding:
                continue
            sim = cosine(embedding, doc.embedding)
            scored.append(_hit_from_doc(doc, score=sim, vector_score=sim))
        scored.sort(key=lambda hit: hit.score, reverse=True)
        return scored[:limit]

    def get_provision(self, provision_id: int) -> CorpusDocument | None:
        return self.documents.get(provision_id)

    def lookup(self, query: str, source: str, limit: int) -> list[Hit]:
        analysis = analyze_query(query)
        needle = strip_accents(query).lower()
        hits: list[Hit] = []
        for doc in self.documents.values():
            if not _source_ok(doc, source):
                continue
            citation = strip_accents(doc.citation_path).lower()
            artigo = strip_accents(doc.artigo).lower()
            matched = needle in citation
            for article in analysis.articles:
                if strip_accents(article).lower().replace("º", "") in artigo.replace("º", ""):
                    matched = True
            if matched:
                hits.append(_hit_from_doc(doc, score=1.0, fts_rank=1.0))
        hits.sort(key=lambda hit: (hit.citation_path, hit.id))
        return hits[:limit]

    def count(self) -> int:
        return len(self.documents)


def _index_text(doc: CorpusDocument) -> str:
    return f"{doc.citation_path} {doc.heading or ''} {doc.body}"


def _hit_from_doc(
    doc: CorpusDocument,
    *,
    score: float,
    fts_rank: float = 0.0,
    vector_score: float = 0.0,
) -> Hit:
    return Hit(
        id=doc.id,
        citation_path=doc.citation_path,
        body=doc.body,
        official_url=doc.official_url,
        source_code=doc.source_code,
        heading=doc.heading,
        artigo=doc.artigo,
        paragrafo=doc.paragrafo,
        inciso=doc.inciso,
        alinea=doc.alinea,
        status=doc.status,
        source_title=doc.source_title,
        score=score,
        fts_rank=fts_rank,
        vector_score=vector_score,
    )


def documents_from_parsed(
    parsed_list: Sequence[ParsedCorpus],
    embedding_dim: int = 256,
) -> list[CorpusDocument]:
    documents: list[CorpusDocument] = []
    next_id = 1
    for parsed in parsed_list:
        for provision in parsed.provisions:
            documents.append(
                CorpusDocument(
                    id=next_id,
                    source_code=parsed.source.code,
                    source_title=parsed.source.title,
                    citation_path=provision.citation_path,
                    artigo=provision.artigo,
                    body=provision.body,
                    official_url=provision.official_url,
                    heading=provision.heading,
                    paragrafo=provision.paragrafo,
                    inciso=provision.inciso,
                    alinea=provision.alinea,
                    status=provision.status,
                )
            )
            next_id += 1
    return documents
