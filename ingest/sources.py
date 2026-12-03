from __future__ import annotations

from pathlib import Path

from ingest.parser import SourceMeta

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"

KNOWN_SOURCES: dict[str, SourceMeta] = {
    "EC-132-2023": SourceMeta(
        code="EC-132-2023",
        short_citation="EC 132/2023",
        title="Emenda Constitucional nº 132, de 20 de dezembro de 2023",
        kind="emenda_constitucional",
        year=2023,
        number=132,
        official_url="https://www.planalto.gov.br/ccivil_03/constituicao/emendas/emc/emc132.htm",
        published_at="2023-12-20",
    ),
    "LC-214-2025": SourceMeta(
        code="LC-214-2025",
        short_citation="LC 214/2025",
        title="Lei Complementar nº 214, de 16 de janeiro de 2025",
        kind="lei_complementar",
        year=2025,
        number=214,
        official_url="https://www.planalto.gov.br/ccivil_03/leis/lcp/lcp214.htm",
        published_at="2025-01-16",
    ),
}

URL_CODE_HINTS: tuple[tuple[str, str], ...] = (
    ("emc132", "EC-132-2023"),
    ("emc/emc132", "EC-132-2023"),
    ("lcp214", "LC-214-2025"),
    ("lcp/lcp214", "LC-214-2025"),
)


def infer_source_code(url_or_path: str) -> str | None:
    lowered = url_or_path.lower()
    for hint, code in URL_CODE_HINTS:
        if hint in lowered:
            return code
    return None


def source_for(code: str) -> SourceMeta:
    try:
        return KNOWN_SOURCES[code]
    except KeyError as exc:
        raise ValueError(f"Unknown legal source code: {code}") from exc
