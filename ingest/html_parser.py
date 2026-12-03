from __future__ import annotations

from bs4 import BeautifulSoup

from ingest.parser import ParsedCorpus, SourceMeta, parse_legal_document

NOISE_PHRASES = (
    "presidência da república",
    "casa civil",
    "secretaria especial para assuntos jurídicos",
    "este texto não substitui o publicado no dou",
    "publicado no dou",
    "página inicial",
)


def html_to_legal_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()
    blocks: list[str] = []
    for element in soup.find_all(["p", "h1", "h2", "h3", "h4", "blockquote", "li", "div"]):
        text = element.get_text(" ", strip=True)
        if not text:
            continue
        lowered = text.lower()
        if any(phrase in lowered for phrase in NOISE_PHRASES):
            continue
        blocks.append(text)
    if blocks:
        return "\n".join(blocks)
    return soup.get_text("\n")


def parse_html_document(html: str, source: SourceMeta) -> ParsedCorpus:
    text = html_to_legal_text(html)
    return parse_legal_document(text, source=source)
