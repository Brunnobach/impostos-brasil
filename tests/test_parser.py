from __future__ import annotations

from pathlib import Path

from ingest.parser import ParsedCorpus, SourceMeta, build_citation_path, parse_legal_document
from ingest.sources import FIXTURE_DIR

SAMPLE = """---
code: LC-214-2025
short_citation: LC 214/2025
title: Lei Complementar nº 214, de 16 de janeiro de 2025
kind: lei_complementar
year: 2025
number: 214
official_url: https://www.planalto.gov.br/ccivil_03/leis/lcp/lcp214.htm
---

LIVRO I
DAS NORMAS GERAIS DO IBS E DA CBS

TÍTULO I
DA INCIDÊNCIA

CAPÍTULO I
DO FATO GERADOR

Art. 4º O IBS e a CBS incidem sobre operações onerosas com bens ou com serviços.

§ 1º As operações não onerosas com bens ou com serviços serão tributadas
nas hipóteses expressamente previstas nesta Lei Complementar.

I - nas operações onerosas;
II - nas operações não onerosas previstas nesta Lei.

a) hipótese residual.

Parágrafo único. Exemplo de parágrafo único em outro artigo não se aplica aqui.
"""


def test_citation_path_matches_legal_style() -> None:
    path = build_citation_path("LC 214/2025", "4º", paragrafo="1º", inciso="I")
    assert path == "LC 214/2025, Art. 4º, § 1º, I"


def test_hierarchical_chunking() -> None:
    parsed = parse_legal_document(SAMPLE)
    citations = [item.citation_path for item in parsed.provisions]
    assert "LC 214/2025, Art. 4º" in citations
    assert "LC 214/2025, Art. 4º, § 1º" in citations
    assert "LC 214/2025, Art. 4º, § 1º, I" in citations
    assert "LC 214/2025, Art. 4º, § 1º, II" in citations
    assert "LC 214/2025, Art. 4º, § 1º, II, a" in citations
    caput = next(item for item in parsed.provisions if item.citation_path == "LC 214/2025, Art. 4º")
    assert "incidem sobre operações onerosas" in caput.body
    assert caput.livro and "Livro I" in caput.livro
    assert caput.artigo == "4º"


def test_fixtures_parse_key_provisions() -> None:
    ec = parse_legal_document((FIXTURE_DIR / "ec132_2023.txt").read_text(encoding="utf-8"))
    lc = parse_legal_document((FIXTURE_DIR / "lc214_2025.txt").read_text(encoding="utf-8"))
    assert isinstance(ec, ParsedCorpus)
    ec_paths = {item.citation_path for item in ec.provisions}
    lc_paths = {item.citation_path for item in lc.provisions}
    assert any("Art. 156-A" in path for path in ec_paths)
    assert any("ADCT, Art. 125" in path for path in ec_paths)
    assert any(path == "LC 214/2025, Art. 31" for path in lc_paths)
    assert any("Art. 4º, § 1º" in path for path in lc_paths)
    assert any("Art. 409" in path for path in lc_paths)
    split = next(item for item in lc.provisions if item.citation_path == "LC 214/2025, Art. 31")
    assert "split payment" in split.body.lower()


def test_source_meta_from_unknown_requires_explicit() -> None:
    source = SourceMeta(
        code="LC-214-2025",
        short_citation="LC 214/2025",
        title="x",
        kind="lei_complementar",
        year=2025,
        number=214,
        official_url="https://example.org",
    )
    parsed = parse_legal_document("Art. 1º Texto.", source=source)
    assert parsed.provisions[0].artigo == "1º"


def test_fixture_dir_exists() -> None:
    assert Path(FIXTURE_DIR, "ec132_2023.txt").is_file()
    assert Path(FIXTURE_DIR, "lc214_2025.txt").is_file()
