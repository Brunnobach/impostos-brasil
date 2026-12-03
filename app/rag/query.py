from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

LEGAL_PHRASES: tuple[str, ...] = (
    "split payment",
    "alíquota de referência",
    "aliquota de referencia",
    "alíquotas de referência",
    "imposto seletivo",
    "não cumulatividade",
    "nao cumulatividade",
    "comitê gestor",
    "comite gestor",
    "simples nacional",
    "zona franca de manaus",
    "zona franca",
    "cesta básica",
    "cesta basica",
    "cashback",
    "art. 156-a",
    "artigo 156-a",
    "156-a",
)

OUT_OF_SCOPE_MARKERS: tuple[str, ...] = (
    "imposto de renda",
    "irpf",
    "clt",
    "férias",
    "ferias",
    "inpi",
    "marca registrada",
    "maria da penha",
    "medidas protetivas",
    "irs",
    "internal revenue",
    "criptomoedas no imposto de renda",
    "bitcoin",
    "imposto de renda americano",
)

IN_SCOPE_MARKERS: tuple[str, ...] = (
    "ibs",
    "cbs",
    "imposto seletivo",
    "reforma tributária",
    "reforma tributaria",
    "ec 132",
    "lc 214",
    "split payment",
    "alíquota de referência",
    "aliquota de referencia",
    "comitê gestor",
    "comite gestor",
    "cashback",
    "cesta básica",
    "icms",
    "iss",
    "pis",
    "cofins",
    "ipi",
    "zona franca",
    "simples nacional",
    "156-a",
    "156-b",
    "não cumulativ",
    "nao cumulativ",
)

ARTICLE_RE = re.compile(
    r"\bart(?:igo)?\.?\s*(\d+[ºo°]?(?:-[A-Za-z])?)",
    re.IGNORECASE,
)


def strip_accents(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def tokenize(value: str) -> set[str]:
    lowered = strip_accents(value.lower())
    return set(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", lowered))


@dataclass(frozen=True)
class QueryAnalysis:
    original: str
    articles: tuple[str, ...]
    phrases: tuple[str, ...]
    in_scope: bool
    out_of_scope: bool


def analyze_query(question: str) -> QueryAnalysis:
    lowered = strip_accents(question.lower())
    articles = tuple(
        match.group(1).replace("o", "º").replace("°", "º")
        for match in ARTICLE_RE.finditer(question)
    )
    phrases = tuple(phrase for phrase in LEGAL_PHRASES if strip_accents(phrase) in lowered)
    in_scope = any(marker in lowered for marker in IN_SCOPE_MARKERS)
    out_of_scope = any(marker in lowered for marker in OUT_OF_SCOPE_MARKERS)
    return QueryAnalysis(
        original=question,
        articles=articles,
        phrases=phrases,
        in_scope=in_scope,
        out_of_scope=out_of_scope,
    )
