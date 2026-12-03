from __future__ import annotations

from ingest.html_parser import html_to_legal_text, parse_html_document
from ingest.sources import FIXTURE_DIR, source_for


def test_planalto_html_fixture_extracts_articles() -> None:
    html = (FIXTURE_DIR / "planalto_sample.html").read_text(encoding="utf-8")
    text = html_to_legal_text(html)
    assert "Art. 31" in text
    assert "Presidência da República" not in text
    parsed = parse_html_document(html, source_for("LC-214-2025"))
    citations = [item.citation_path for item in parsed.provisions]
    assert "LC 214/2025, Art. 1º" in citations
    assert "LC 214/2025, Art. 4º, § 1º" in citations
    assert any("Art. 31" in path for path in citations)
    split = next(
        item
        for item in parsed.provisions
        if "Art. 31" in item.citation_path and item.inciso is None
    )
    assert "split payment" in split.body.lower()
