from __future__ import annotations

import re
from dataclasses import dataclass, field

FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)

LIVRO_RE = re.compile(
    r"^LIVRO\s+([IVXLCDM]+|\d+)(?:\s*[-–—:]\s*(.*))?$",
    re.IGNORECASE,
)
TITULO_RE = re.compile(
    r"^T[ÍI]TULO\s+([IVXLCDM]+|\d+)(?:\s*[-–—:]\s*(.*))?$",
    re.IGNORECASE,
)
CAPITULO_RE = re.compile(
    r"^CAP[ÍI]TULO\s+([IVXLCDM]+|\d+)(?:\s*[-–—:]\s*(.*))?$",
    re.IGNORECASE,
)
SECAO_RE = re.compile(
    r"^SE[ÇC][ÃA]O\s+([IVXLCDM]+|\d+[A-Z]?(?:-[A-Z])?)(?:\s*[-–—:]\s*(.*))?$",
    re.IGNORECASE,
)
SUBSECAO_RE = re.compile(
    r"^SUBSE[ÇC][ÃA]O\s+([IVXLCDM]+|\d+)(?:\s*[-–—:]\s*(.*))?$",
    re.IGNORECASE,
)
ARTIGO_RE = re.compile(
    r"^Art\.\s*(\d+[ºo°]?(?:-[A-Z])?)\.?\s*(.*)$",
    re.IGNORECASE,
)
PARAGRAFO_RE = re.compile(r"^§\s*(\d+[ºo°]?(?:-[A-Z])?)\.?\s*(.*)$")
PARAGRAFO_UNICO_RE = re.compile(
    r"^Par[áa]grafo\s+[úu]nico\.?\s*(.*)$",
    re.IGNORECASE,
)
INCISO_RE = re.compile(r"^([IVXLCDM]+(?:-[A-Z])?)\s*[-–—]\s*(.*)$")
ALINEA_RE = re.compile(r"^([a-z])\)\s*(.*)$")
ITEM_RE = re.compile(r"^(\d+)\.\s+(.*)$")
ADCT_RE = re.compile(
    r"ato das disposi[cç][oõ]es constitucionais transit[oó]rias",
    re.IGNORECASE,
)
SKIP_LINE_RE = re.compile(
    r"^(\.{5,}|_{5,}|\(NR\)|texto compilado|produ[cç][aã]o de efeitos|"
    r"vig[eê]ncia|promulga[cç][aã]o partes vetadas)$",
    re.IGNORECASE,
)
NAMED_HEADING_RE = re.compile(r"^[A-ZÁÉÍÓÚÂÊÔÃÕÇÜ0-9][A-ZÁÉÍÓÚÂÊÔÃÕÇÜ0-9\s\-–—,()]{7,}$")


@dataclass
class SourceMeta:
    code: str
    short_citation: str
    title: str
    kind: str
    year: int
    number: int
    official_url: str
    published_at: str | None = None


@dataclass
class ProvisionDraft:
    citation_path: str
    artigo: str
    body: str
    livro: str | None = None
    titulo: str | None = None
    capitulo: str | None = None
    secao: str | None = None
    subsecao: str | None = None
    paragrafo: str | None = None
    inciso: str | None = None
    alinea: str | None = None
    item: str | None = None
    contexto: str | None = None
    heading: str | None = None
    status: str = "vigente"
    official_url: str = ""


@dataclass
class ParsedCorpus:
    source: SourceMeta
    provisions: list[ProvisionDraft] = field(default_factory=list)


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    match = FRONT_MATTER_RE.search(text)
    if not match:
        return {}, text
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip().strip('"')
    return meta, text[match.end() :]


def _join_label(kind: str, number: str, rest: str | None) -> str:
    label = f"{kind} {number}".strip()
    rest = (rest or "").strip()
    if rest:
        return f"{label} — {rest}"
    return label


def format_ordinal_artigo(raw: str, *, as_paragraph: bool = False) -> str:
    """Keep the ordinal mark from the source; do not invent º on Art. 31."""
    value = raw.replace("°", "º")
    if re.fullmatch(r"\d+o", value):
        value = value[:-1] + "º"
    if as_paragraph and re.fullmatch(r"\d+", value):
        return f"{value}º"
    return value


def build_citation_path(
    short_citation: str,
    artigo: str,
    *,
    contexto: str | None = None,
    paragrafo: str | None = None,
    inciso: str | None = None,
    alinea: str | None = None,
    item: str | None = None,
) -> str:
    parts = [short_citation]
    if contexto:
        parts.append(contexto)
    parts.append(f"Art. {format_ordinal_artigo(artigo)}")
    if paragrafo:
        if paragrafo.lower() in {"único", "unico"}:
            parts.append("parágrafo único")
        else:
            parts.append(f"§ {format_ordinal_artigo(paragrafo, as_paragraph=True)}")
    if inciso:
        parts.append(inciso)
    if alinea:
        parts.append(alinea)
    if item:
        parts.append(item)
    return ", ".join(parts)


def _is_structural(line: str) -> bool:
    return bool(
        LIVRO_RE.match(line)
        or TITULO_RE.match(line)
        or CAPITULO_RE.match(line)
        or SECAO_RE.match(line)
        or SUBSECAO_RE.match(line)
        or ARTIGO_RE.match(line)
        or PARAGRAFO_RE.match(line)
        or PARAGRAFO_UNICO_RE.match(line)
        or INCISO_RE.match(line)
        or ALINEA_RE.match(line)
        or ITEM_RE.match(line)
    )


class HierarchicalParser:
    """Chunk Brazilian legislation by Livro/Título/Capítulo/Seção/Artigo/§/Inciso/Alínea."""

    def __init__(self, source: SourceMeta) -> None:
        self.source = source
        self.livro: str | None = None
        self.titulo: str | None = None
        self.capitulo: str | None = None
        self.secao: str | None = None
        self.subsecao: str | None = None
        self.heading: str | None = None
        self.contexto: str | None = None
        self.artigo: str | None = None
        self.paragrafo: str | None = None
        self.inciso: str | None = None
        self.alinea: str | None = None
        self.item: str | None = None
        self.body_parts: list[str] = []
        self.provisions: list[ProvisionDraft] = []

    def parse(self, text: str) -> list[ProvisionDraft]:
        for raw in text.splitlines():
            line = _clean_line(raw)
            if not line:
                continue
            if SKIP_LINE_RE.match(line):
                continue
            if ADCT_RE.search(line):
                self._flush()
                self.contexto = "ADCT"
                continue
            if self._handle_structure(line):
                continue
            if self.artigo is None:
                continue
            self.body_parts.append(line)
        self._flush()
        return self.provisions

    def _handle_structure(self, line: str) -> bool:
        match = LIVRO_RE.match(line)
        if match:
            self._flush()
            self.livro = _join_label("Livro", match.group(1), match.group(2))
            self.titulo = self.capitulo = self.secao = self.subsecao = None
            self.heading = None
            return True
        match = TITULO_RE.match(line)
        if match:
            self._flush()
            self.titulo = _join_label("Título", match.group(1), match.group(2))
            self.capitulo = self.secao = self.subsecao = None
            self.heading = None
            return True
        match = CAPITULO_RE.match(line)
        if match:
            self._flush()
            self.capitulo = _join_label("Capítulo", match.group(1), match.group(2))
            self.secao = self.subsecao = None
            self.heading = None
            return True
        match = SECAO_RE.match(line)
        if match:
            self._flush()
            self.secao = _join_label("Seção", match.group(1), match.group(2))
            self.subsecao = None
            self.heading = None
            return True
        match = SUBSECAO_RE.match(line)
        if match:
            self._flush()
            self.subsecao = _join_label("Subseção", match.group(1), match.group(2))
            self.heading = None
            return True
        match = ARTIGO_RE.match(line)
        if match:
            self._flush()
            self.artigo = format_ordinal_artigo(match.group(1))
            self.paragrafo = self.inciso = self.alinea = self.item = None
            rest = (match.group(2) or "").strip()
            if rest:
                self.body_parts.append(rest)
            return True
        match = PARAGRAFO_RE.match(line)
        if match and self.artigo:
            self._flush()
            self.paragrafo = format_ordinal_artigo(match.group(1), as_paragraph=True)
            self.inciso = self.alinea = self.item = None
            rest = (match.group(2) or "").strip()
            if rest:
                self.body_parts.append(rest)
            return True
        match = PARAGRAFO_UNICO_RE.match(line)
        if match and self.artigo:
            self._flush()
            self.paragrafo = "único"
            self.inciso = self.alinea = self.item = None
            rest = (match.group(1) or "").strip()
            if rest:
                self.body_parts.append(rest)
            return True
        match = INCISO_RE.match(line)
        if match and self.artigo:
            self._flush()
            self.inciso = match.group(1)
            self.alinea = self.item = None
            rest = (match.group(2) or "").strip()
            if rest:
                self.body_parts.append(rest)
            return True
        match = ALINEA_RE.match(line)
        if match and self.artigo:
            self._flush()
            self.alinea = match.group(1)
            self.item = None
            rest = (match.group(2) or "").strip()
            if rest:
                self.body_parts.append(rest)
            return True
        match = ITEM_RE.match(line)
        if match and self.artigo and self.alinea:
            self._flush()
            self.item = match.group(1)
            rest = (match.group(2) or "").strip()
            if rest:
                self.body_parts.append(rest)
            return True
        if NAMED_HEADING_RE.match(line) and not _is_structural(line):
            self.heading = line.strip().title() if line.isupper() else line.strip()
            # Keep all-caps legal headings readable but preserve original as well.
            self.heading = line.strip()
            return True
        return False

    def _flush(self) -> None:
        body = " ".join(part.strip() for part in self.body_parts if part.strip()).strip()
        if self.artigo and body:
            self.provisions.append(
                ProvisionDraft(
                    citation_path=build_citation_path(
                        self.source.short_citation,
                        self.artigo,
                        contexto=self.contexto,
                        paragrafo=self.paragrafo,
                        inciso=self.inciso,
                        alinea=self.alinea,
                        item=self.item,
                    ),
                    artigo=self.artigo,
                    body=body,
                    livro=self.livro,
                    titulo=self.titulo,
                    capitulo=self.capitulo,
                    secao=self.secao,
                    subsecao=self.subsecao,
                    paragrafo=self.paragrafo,
                    inciso=self.inciso,
                    alinea=self.alinea,
                    item=self.item,
                    contexto=self.contexto,
                    heading=self.heading,
                    official_url=self.source.official_url,
                )
            )
        self.body_parts = []


def _clean_line(raw: str) -> str:
    line = raw.replace("\u00a0", " ").strip()
    line = line.lstrip(">").strip()
    line = line.strip('"').strip()
    line = re.sub(r"\s+", " ", line)
    return line


def meta_from_mapping(data: dict[str, str]) -> SourceMeta:
    return SourceMeta(
        code=data["code"],
        short_citation=data["short_citation"],
        title=data["title"],
        kind=data["kind"],
        year=int(data["year"]),
        number=int(data["number"]),
        official_url=data["official_url"],
        published_at=data.get("published_at") or None,
    )


def parse_legal_document(text: str, source: SourceMeta | None = None) -> ParsedCorpus:
    meta_map, body = parse_front_matter(text)
    if source is None:
        if "code" not in meta_map:
            raise ValueError("Source metadata is required (front matter or SourceMeta).")
        source = meta_from_mapping(meta_map)
    provisions = HierarchicalParser(source).parse(body)
    return ParsedCorpus(source=source, provisions=provisions)
