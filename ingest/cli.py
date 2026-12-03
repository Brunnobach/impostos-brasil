from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

from app.config import get_settings
from app.corpus import load_fixture_corpora, parse_path
from app.db import get_session_factory, init_db
from ingest.parser import parse_legal_document
from ingest.sources import infer_source_code, source_for
from ingest.store import persist_corpus, provision_count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ingest.cli",
        description="Ingere o corpus da Reforma Tributária (EC 132/2023 e LC 214/2025).",
    )
    parser.add_argument(
        "--source",
        choices=("fixtures", "url", "file"),
        default="fixtures",
        help="Origem: fixtures locais, URL oficial do Planalto, ou arquivo HTML/texto.",
    )
    parser.add_argument("--url", help="URL oficial (ex.: página do Planalto).")
    parser.add_argument("--path", type=Path, help="Arquivo HTML ou texto local.")
    parser.add_argument(
        "--code",
        choices=("EC-132-2023", "LC-214-2025"),
        help="Código da norma, obrigatório para HTML sem front matter.",
    )
    parser.add_argument(
        "--if-empty",
        action="store_true",
        help="Não faz nada se a tabela de dispositivos já tiver linhas.",
    )
    return parser


def ingest_fixtures() -> int:
    total = 0
    session = get_session_factory()()
    try:
        for parsed in load_fixture_corpora():
            total += persist_corpus(session, parsed)
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
    return total


def ingest_url(url: str, code: str | None) -> int:
    resolved = code or infer_source_code(url)
    if resolved is None:
        raise SystemExit("Informe --code (EC-132-2023 ou LC-214-2025) para esta URL.")
    source = source_for(resolved)
    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        response = client.get(url)
        response.raise_for_status()
        html = response.text
    from ingest.html_parser import parse_html_document

    parsed = parse_html_document(html, source)
    return _persist_one(parsed)


def ingest_file(path: Path, code: str | None) -> int:
    if not path.exists():
        raise SystemExit(f"Arquivo não encontrado: {path}")
    resolved = code or infer_source_code(str(path))
    if path.suffix.lower() in {".html", ".htm"}:
        parsed = parse_path(path, source_code=resolved)
    else:
        text = path.read_text(encoding="utf-8")
        source = source_for(resolved) if resolved else None
        parsed = parse_legal_document(text, source=source)
    return _persist_one(parsed)


def _persist_one(parsed: object) -> int:
    from ingest.parser import ParsedCorpus

    assert isinstance(parsed, ParsedCorpus)
    session = get_session_factory()()
    try:
        total = persist_corpus(session, parsed)
        session.commit()
        return total
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()
    if settings.skip_db_init:
        print("SKIP_DB_INIT=true; ingestão abortada.", file=sys.stderr)
        return 1
    init_db()
    session = get_session_factory()()
    try:
        existing = provision_count(session)
    finally:
        session.close()
    if args.if_empty and existing:
        print(f"Corpus já possui {existing} dispositivos; nada a fazer.")
        return 0
    if args.source == "fixtures":
        total = ingest_fixtures()
        print(f"Ingeridos {total} dispositivos a partir das fixtures.")
        return 0
    if args.source == "url":
        if not args.url:
            raise SystemExit("--url é obrigatório quando --source url")
        total = ingest_url(args.url, args.code)
        print(f"Ingeridos {total} dispositivos a partir de {args.url}.")
        return 0
    if not args.path:
        raise SystemExit("--path é obrigatório quando --source file")
    total = ingest_file(args.path, args.code)
    print(f"Ingeridos {total} dispositivos a partir de {args.path}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
