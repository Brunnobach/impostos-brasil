"""Recuperação de alíquotas vigentes (tabela ``tax_rates``) para perguntas práticas."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app.config import Settings
from app.rag.embeddings import get_embedder
from app.rag.query import strip_accents, tokenize
from app.rag.rrf import reciprocal_rank_fusion
from app.rag.types import Hit

UF_NAMES = {
    "acre": "AC",
    "alagoas": "AL",
    "amapa": "AP",
    "amazonas": "AM",
    "bahia": "BA",
    "ceara": "CE",
    "distrito federal": "DF",
    "espirito santo": "ES",
    "goias": "GO",
    "maranhao": "MA",
    "mato grosso do sul": "MS",
    "mato grosso": "MT",
    "minas gerais": "MG",
    "para": "PA",
    "paraiba": "PB",
    "parana": "PR",
    "pernambuco": "PE",
    "piaui": "PI",
    "rio de janeiro": "RJ",
    "rio grande do norte": "RN",
    "rio grande do sul": "RS",
    "rondonia": "RO",
    "roraima": "RR",
    "santa catarina": "SC",
    "sao paulo": "SP",
    "sergipe": "SE",
    "tocantins": "TO",
}
UF_CODES = set(UF_NAMES.values())

# tributos que NÃO são do consumo da reforma (o app agora também responde sobre eles)
TAX_TOKENS = {
    "iss",
    "issqn",
    "icms",
    "iptu",
    "itbi",
    "ipva",
    "itcmd",
    "irpj",
    "csll",
    "pis",
    "cofins",
    "ipi",
    "iof",
    "mei",
    "pasep",
    "irpf",
    "itr",
    "simples",
}
# palavra/frase -> tax_code (consulta direta de alíquota/tabela, sem LLM)
DIRECT_TOKEN_CODES = {
    "irpf": "IRPF",
    "irpj": "IRPJ",
    "csll": "CSLL",
    "pis": "PIS",
    "cofins": "COFINS",
    "ipi": "IPI",
    "iof": "IOF",
    "itr": "ITR",
    "iss": "ISS",
    "issqn": "ISS",
    "icms": "ICMS",
    "ipva": "IPVA",
    "itcmd": "ITCMD",
    "iptu": "IPTU",
    "itbi": "ITBI",
}
DIRECT_PHRASE_CODES = (
    ("simples nacional", "SIMPLES_NACIONAL"),
    ("imposto de renda pessoa fisica", "IRPF"),
    ("imposto de renda pessoa juridica", "IRPJ"),
    ("imposto de importacao", "II"),
    ("imposto de exportacao", "IE"),
    ("imposto sobre operacoes financeiras", "IOF"),
    ("imposto de renda", "IRPF"),
)
# perguntas "do negócio" (precisam de várias esferas) não são consulta direta
NON_DIRECT_PHRASES = (
    "devo pagar",
    "tenho que pagar",
    "quais impostos",
    "quais tributos",
    "quanto pago",
    "impostos federais",
    "impostos estaduais",
    "impostos municipais",
    "lucro presumido",
    "lucro real",
    "fator r",
)
WANT_ALL_TOKENS = {"tabela", "tabelas", "todas", "todos", "completa", "faixas", "faixa"}
STOPWORDS = {
    "qual",
    "quais",
    "quanto",
    "como",
    "para",
    "pelo",
    "pela",
    "sobre",
    "valor",
    "taxa",
    "aliquota",
    "aliquotas",
    "imposto",
    "impostos",
    "tabela",
    "tabelas",
    "2026",
    "2025",
    "vigente",
    "atual",
    "uma",
    "uns",
    "que",
    "dos",
    "das",
    "nos",
    "nas",
    "com",
    "por",
}
BUSINESS_TOKENS = {
    "empresa",
    "empresas",
    "empresario",
    "empresaria",
    "negocio",
    "cnpj",
    "regime",
    "regimes",
    "presumido",
    "escritorio",
    "prestadora",
    "prestador",
    "engenharia",
    "arquitetura",
    "construtora",
    "comercio",
    "industria",
    "loja",
    "lojista",
    "concessionaria",
    "revenda",
    "revendedora",
    "distribuidora",
}
BUSINESS_PHRASES = (
    "simples nacional",
    "lucro presumido",
    "lucro real",
    "fator r",
    "devo pagar",
    "tenho que pagar",
    "quais impostos",
    "quais tributos",
    "quanto pago",
    "impostos federais",
    "impostos estaduais",
    "impostos municipais",
)
SPHERE_TOKENS = {"federal", "federais", "estadual", "estaduais", "municipal", "municipais"}
REFORM_TOKENS = {"ibs", "cbs", "ec", "reforma", "seletivo", "cashback"}
REFORM_PHRASES = ("reforma tributaria", "imposto seletivo", "split payment", "lc 214", "ec 132")
ENGINEERING_TOKENS = {
    "engenharia",
    "arquitetura",
    "engenheiro",
    "engenheira",
    "construtora",
    "obras",
}

MAX_TAX_HITS = 18


@dataclass
class TaxIntent:
    practical: bool
    uf: str | None
    municipality: str | None
    reform: bool
    engineering: bool
    business: bool = False
    codes: tuple[str, ...] = ()
    want_all: bool = False
    ufs: tuple[str, ...] = ()
    mentioned: tuple[str, ...] = ()
    fast_ok: bool = True


def _uf_of(name: str, municipalities: list[tuple[str, str]]) -> str:
    return next((u for n, u in municipalities if n == name), "")


def detect_ufs(question: str) -> list[str]:
    """Todas as UFs citadas (nome ou sigla), em ordem de aparição, sem repetir."""
    found: list[tuple[int, str]] = []
    lowered = strip_accents(question).lower()
    masked = lowered
    for name in sorted(UF_NAMES, key=len, reverse=True):
        if name == "para":  # "para" é palavra comum; só vale "Pará"/"do Pará" com maiúscula
            continue
        for m in re.finditer(rf"\b{name}\b", masked):
            found.append((m.start(), UF_NAMES[name]))
            masked = masked[: m.start()] + " " * (m.end() - m.start()) + masked[m.end() :]
    for m in re.finditer(r"\bPará\b|\b(?:do|de|no|em) Para\b", question):
        found.append((m.start(), "PA"))
    for m in re.finditer(r"\b([A-Z]{2})\b", question):
        if m.group(1) in UF_CODES:
            found.append((m.start(), m.group(1)))
    out: list[str] = []
    for _, code in sorted(found):
        if code not in out:
            out.append(code)
    return out


ANALYTIC_MARKERS = (
    "compar",
    "analise",
    "cenario",
    "faturamento",
    "margem",
    "regimes",
    "abrir",
    "melhor estado",
    "mais vantajoso",
    "vantajos",
    "recomend",
    "concessionaria",
    "simul",
    "planejamento",
    "estrategia",
    "vale a pena",
)


def is_direct_question(question: str, ufs: list[str] | None = None) -> bool:
    """Consulta curta e direta (cabe no caminho rápido, sem LLM)."""
    if len(question) > 200:
        return False
    lowered = strip_accents(question).lower()
    if any(m in lowered for m in ANALYTIC_MARKERS):
        return False
    if question.count("\n") >= 2 or re.search(r"(^|\n)\s*(\d+[.)]|[-•*])\s", question):
        return False
    if len(ufs if ufs is not None else detect_ufs(question)) > 1:
        return False
    tokens = tokenize(question)
    distinct = {c for t, c in DIRECT_TOKEN_CODES.items() if t in tokens}
    return len(distinct) < 3


def detect_intent(question: str, municipalities: list[tuple[str, str]]) -> TaxIntent:
    lowered = strip_accents(question).lower()
    tokens = tokenize(question)
    municipality: str | None = None
    uf: str | None = None
    for name, _uf in municipalities:
        if strip_accents(name).lower() in lowered:
            municipality, uf = name, _uf
            break
    ufs = detect_ufs(question)
    if municipality and _uf_of(municipality, municipalities) not in ufs:
        ufs.insert(0, _uf_of(municipality, municipalities))
    if uf is None and ufs:
        uf = ufs[0]
    reform = bool(tokens & REFORM_TOKENS) or any(p in lowered for p in REFORM_PHRASES)
    codes: list[str] = []
    for tok, code in DIRECT_TOKEN_CODES.items():
        if tok in tokens and code not in codes:
            codes.append(code)
    for phrase, code in DIRECT_PHRASE_CODES:
        if phrase in lowered and code not in codes:
            if phrase == "imposto de renda" and ("IRPJ" in codes or "IRPF" in codes):
                continue
            codes.append(code)
    practical = bool(
        codes
        or tokens & TAX_TOKENS
        or tokens & BUSINESS_TOKENS
        or tokens & SPHERE_TOKENS
        or any(p in lowered for p in BUSINESS_PHRASES)
        or municipality
    )
    # perguntas só sobre a reforma continuam no caminho original (sem tax_rates)
    if reform and not (tokens & TAX_TOKENS or tokens & BUSINESS_TOKENS or municipality):
        practical = False
    engineering = bool(tokens & ENGINEERING_TOKENS)
    business = bool(
        tokens & BUSINESS_TOKENS or engineering or any(p in lowered for p in BUSINESS_PHRASES)
    )
    fast_ok = is_direct_question(question, ufs)
    direct = (
        bool(codes)
        and fast_ok
        and not (
            tokens & BUSINESS_TOKENS or engineering or any(p in lowered for p in NON_DIRECT_PHRASES)
        )
    )
    if direct:
        business = False
    return TaxIntent(
        practical,
        uf,
        municipality,
        reform,
        engineering,
        business,
        codes=tuple(codes) if direct else (),
        want_all=bool(tokens & WANT_ALL_TOKENS),
        ufs=tuple(ufs),
        mentioned=tuple(codes),
        fast_ok=fast_ok,
    )


def _forced_patterns(intent: TaxIntent) -> list[tuple[str, str]]:
    if not intent.business:
        return []
    pats: list[tuple[str, str]] = [
        ("IRPJ", "Alíquota básica%"),
        ("IRPJ", "Adicional sobre%"),
        ("IRPJ", "Presunção Lucro Presumido - serviços em geral e atividades%"),
        ("CSLL", "Alíquota geral%"),
        ("CSLL", "Presunção Lucro Presumido - atividades do art. 15%"),
        ("PIS", "Regime cumulativo"),
        ("PIS", "Regime não cumulativo"),
        ("COFINS", "Regime cumulativo"),
        ("COFINS", "Regime não cumulativo"),
        ("SIMPLES_NACIONAL", "Fator R%"),
        ("ISS", "Alíquota máxima (regra nacional)"),
        ("ICMS", "Incidência%"),
        ("ICMS", "Alíquota interna modal%"),
    ]
    if intent.engineering:
        pats += [
            ("SIMPLES_NACIONAL", "Obras de engenharia%"),
            ("SIMPLES_NACIONAL", "Anexo III%"),
            ("SIMPLES_NACIONAL", "Anexo IV%"),
            ("SIMPLES_NACIONAL", "Anexo V%"),
            ("ISS", "Item 7.01%"),
        ]
    return pats


def _brl_short(text: str) -> str:
    return text.replace("R$ ", "R$")


_GROUP_SPLIT = re.compile(r" — Faixa (\d+): ")


def _group_key(row: dict[str, Any]) -> tuple[str, str] | None:
    match = _GROUP_SPLIT.search(row["category_or_bracket"])
    if not match:
        return None
    return (row["tax_code"], row["category_or_bracket"][: match.start()])


def _band(row: dict[str, Any]) -> str:
    cat = row["category_or_bracket"]
    match = _GROUP_SPLIT.search(cat)
    tail = cat[match.end() :] if match else cat
    tail = re.sub(r"^(RBT12|valor venal)\s*", "", tail)
    rate = row["rate_text"]
    num = row.get("rate_numeric")
    value = f"{float(num):.2f}".replace(".", ",") + "%" if num is not None else rate
    deduct = re.search(r"parcela a deduzir (R\$ [\d.,]+)", rate)
    extra = f", parcela a deduzir {deduct.group(1)}" if deduct else ""
    return f"{tail}: {value}{extra}"


def _tax_hit(
    row: dict[str, Any], *, score: float, group: list[dict[str, Any]] | None = None
) -> Hit:
    place = ""
    if row["sphere"] == "municipal" and row.get("municipality"):
        place = f" [{row['municipality']}/{str(row['uf']).strip()}]"
    elif row["sphere"] == "municipal":
        place = " [regra nacional]"
    elif row["sphere"] == "state" and row.get("uf"):
        place = f" [{str(row['uf']).strip()}]"
    sphere_label = {"federal": "Federal", "state": "Estadual", "municipal": "Municipal"}[
        row["sphere"]
    ]
    if group:
        label = _group_key(row)[1]  # type: ignore[index]
        path = f"{sphere_label} · {row['tax_name']}{place} — {label}"
        body = (
            "Faixas: "
            + "; ".join(_band(r) for r in group)
            + f". (Base: {row['legal_basis'].strip()})"
        )
        if row["tax_code"] == "SIMPLES_NACIONAL":
            body += " Efetiva = (RBT12 × nominal − parcela) ÷ RBT12."
    else:
        path = f"{sphere_label} · {row['tax_name']}{place} — {row['category_or_bracket']}"
        rate = row["rate_text"].strip()
        rate = rate if len(rate) <= 300 else rate[:300].rsplit(" ", 1)[0] + "…"
        body = f"{rate} (Base: {row['legal_basis'].strip()})"
        if row.get("effective_date"):
            body += f" Vigência: {row['effective_date']:%d/%m/%Y}."
        notes = (row.get("notes") or "").strip()
        if notes and (row["category_or_bracket"].startswith(("Fator R", "Incidência"))):
            body += f" Obs.: {notes[:160]}"
    return Hit(
        id=int(row["id"]),
        citation_path=path,
        body=body,
        official_url=str(row["source_url"]),
        source_code="TAX_RATES",
        heading=None,
        artigo="",
        status="vigente",
        source_title="Alíquotas vigentes (fontes oficiais)",
        score=score,
        kind="tax_rate",
    )


_SPHERE_ORDER = {"federal": 0, "state": 1, "municipal": 2}


def _direct_rows(store: Any, question: str, intent: TaxIntent) -> list[dict[str, Any]]:
    """Linhas dos tributos citados.

    Tudo se o tributo tiver poucas linhas ou se a pergunta pediu a tabela; senão as mais aderentes.
    """
    rows = store.tax_rows_by_patterns(
        [(code, "%") for code in intent.codes], intent.uf, intent.municipality
    )
    q_tokens = {t for t in tokenize(question) if len(t) > 2 and t not in STOPWORDS}
    out: list[dict[str, Any]] = []
    for code in intent.codes:
        mine = [r for r in rows if r["tax_code"] == code]
        if len(mine) <= 12 or intent.want_all or any(_group_key(r) for r in mine):
            out.extend(mine)
            continue

        def overlap(r: dict[str, Any]) -> int:
            blob = tokenize(f"{r['category_or_bracket']} {r['rate_text']} {r.get('notes') or ''}")
            return len(q_tokens & blob)

        ranked = sorted(mine, key=lambda r: (-overlap(r), int(r["id"])))
        best = [r for r in ranked if overlap(r) > 0][:6] or ranked[:6]
        out.extend(sorted(best, key=lambda r: int(r["id"])))
    return out


def _state_rows(store: Any, question: str, intent: TaxIntent, uf: str) -> list[dict[str, Any]]:
    """Linhas estaduais de uma UF: tributos citados (ou ICMS/IPVA/ITCMD), mais aderentes antes."""
    cited = [c for c in intent.mentioned if c in {"ICMS", "IPVA", "ITCMD"}]
    wanted = cited or ["ICMS", "IPVA", "ITCMD"]
    rows = store.tax_rows_by_patterns([(c, "%") for c in wanted], uf, None)
    rows = [r for r in rows if r["sphere"] == "state" and str(r["uf"]).strip() == uf]
    q_tokens = {t for t in tokenize(question) if len(t) > 2 and t not in STOPWORDS}

    def overlap(r: dict[str, Any]) -> int:
        blob = tokenize(f"{r['category_or_bracket']} {r['rate_text']} {r.get('notes') or ''}")
        return len(q_tokens & blob)

    rows.sort(key=lambda r: (-overlap(r), int(r["id"])))
    # revezamento entre tributos (ex.: ICMS e IPVA) para nenhum sufocar o outro
    per_code = {c: [r for r in rows if r["tax_code"] == c] for c in wanted}
    picked: list[dict[str, Any]] = []
    while len(picked) < 8 and any(per_code.values()):
        for c in wanted:
            if per_code[c] and len(picked) < 8:
                picked.append(per_code[c].pop(0))
    return picked


def retrieve_tax_hits(
    store: Any,
    question: str,
    intent: TaxIntent,
    cfg: Settings,
) -> list[Hit]:
    if not hasattr(store, "search_tax_fts"):
        return []
    forced = store.tax_rows_by_patterns(_forced_patterns(intent), intent.uf, intent.municipality)
    fts_rows = store.search_tax_fts(question, intent.uf, intent.municipality, 24)
    vec_rows: list[dict[str, Any]] = []
    multi = len(intent.ufs) > 1
    if multi:
        # balanceado por UF citada: o 1º estado não pode sufocar os demais
        forced = [r for r in forced if r["sphere"] != "state"]
        fts_rows = [r for r in fts_rows if r["sphere"] != "state"]
        for uf in intent.ufs:
            forced.extend(_state_rows(store, question, intent, uf))
    if intent.codes:
        # consulta direta (ex.: "tabela do IRPF 2026"): só linhas dos tributos citados
        fts_rows = [r for r in fts_rows if r["tax_code"] in intent.codes]
        forced = _direct_rows(store, question, intent)
    elif cfg.embeddings_enabled:
        vec = get_embedder(cfg).embed([question])[0]
        vec_rows = store.search_tax_vector(vec, intent.uf, intent.municipality, 24)
        if multi:
            vec_rows = [r for r in vec_rows if r["sphere"] != "state"]
    by_id: dict[int, dict[str, Any]] = {}
    for row in [*forced, *fts_rows, *vec_rows]:
        by_id.setdefault(int(row["id"]), row)
    ranked = reciprocal_rank_fusion(
        [[int(r["id"]) for r in fts_rows], [int(r["id"]) for r in vec_rows]],
        k=cfg.rrf_k,
    )
    scores = dict(ranked)
    forced_ids = {int(r["id"]) for r in forced}
    # candidatos: forçados primeiro, depois os mais bem ranqueados
    order = [int(r["id"]) for r in forced]
    order += [doc_id for doc_id, _ in ranked if doc_id not in forced_ids]
    # agrupa faixas (Simples, IPTU) em um único trecho
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    units: list[tuple[str, Any]] = []
    seen_units: set[Any] = set()
    for doc_id in order:
        row = by_id[doc_id]
        key = _group_key(row)
        if key:
            if key not in groups:
                groups[key] = []
                if ("g", key) not in seen_units:
                    units.append(("g", key))
                    seen_units.add(("g", key))
        elif ("r", doc_id) not in seen_units:
            units.append(("r", doc_id))
            seen_units.add(("r", doc_id))
    for row in by_id.values():
        key = _group_key(row)
        if key and key in groups and row["id"] not in {g["id"] for g in groups[key]}:
            groups[key].append(row)
    # faixas de um grupo ranqueado mas não carregado por inteiro: completa via banco
    for key, members in groups.items():
        if len(members) < 5 and hasattr(store, "tax_rows_by_patterns"):
            full = store.tax_rows_by_patterns(
                [(key[0], f"{key[1]} — Faixa %")], intent.uf, intent.municipality
            )
            members[:] = sorted(full, key=lambda r: int(r["id"]))
        else:
            members.sort(key=lambda r: int(r["id"]))
    hits: list[Hit] = []
    for kind, ref in units:
        if kind == "g":
            members = groups[ref]
            if not members:
                continue
            ids = [int(m["id"]) for m in members]
            score = max(
                [scores.get(i, 0.0) for i in ids]
                + [0.05 if any(i in forced_ids for i in ids) else 0.0]
            )
            hits.append(_tax_hit(members[0], score=score, group=members))
        else:
            row = by_id[ref]
            score = scores.get(ref, 0.0) + (0.05 if ref in forced_ids else 0.0)
            hits.append(_tax_hit(row, score=score))
    # mantém todos os forçados; completa com os melhores ranqueados até o teto
    forced_units: list[Hit] = []
    other_units: list[Hit] = []
    for hit, (kind, ref) in zip(hits, units, strict=False):
        is_forced = (kind == "r" and ref in forced_ids) or (
            kind == "g" and any(int(m["id"]) in forced_ids for m in groups[ref])
        )
        (forced_units if is_forced else other_units).append(hit)
    other_units.sort(key=lambda h: h.score, reverse=True)
    cap = MAX_TAX_HITS + (14 if multi else 0)
    chosen = forced_units + other_units[: max(0, cap - len(forced_units))]
    order_map = {"Federal": 0, "Estadual": 1, "Municipal": 2}
    chosen.sort(key=lambda h: order_map.get(h.citation_path.split(" · ")[0], 3))
    return chosen
