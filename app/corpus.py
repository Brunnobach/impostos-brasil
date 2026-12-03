from __future__ import annotations

from pathlib import Path

from ingest.html_parser import parse_html_document
from ingest.parser import ParsedCorpus, parse_legal_document
from ingest.sources import FIXTURE_DIR, source_for


def load_fixture_corpora(fixture_dir: Path | None = None) -> list[ParsedCorpus]:
    directory = fixture_dir or FIXTURE_DIR
    corpora: list[ParsedCorpus] = []
    for path in sorted(directory.glob("*.txt")):
        corpora.append(parse_legal_document(path.read_text(encoding="utf-8")))
    return corpora


def parse_path(path: Path, source_code: str | None = None) -> ParsedCorpus:
    text = path.read_text(encoding="utf-8")
    source = source_for(source_code) if source_code else None
    if path.suffix.lower() in {".html", ".htm"}:
        if source is None:
            raise ValueError("HTML ingestion requires --code (EC-132-2023 or LC-214-2025).")
        return parse_html_document(text, source)
    return parse_legal_document(text, source=source)
