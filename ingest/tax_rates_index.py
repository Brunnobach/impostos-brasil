"""Gera tsv + embedding (bge-m3) das linhas de ``tax_rates`` que ainda não os têm.

Uso (dentro do container do app):  python -m ingest.tax_rates_index [--all]
Idempotente: sem ``--all`` só processa linhas com embedding NULL.
"""

from __future__ import annotations

import sys

from sqlalchemy import text

from app.config import get_settings
from app.db import get_session_factory
from app.rag.embeddings import get_embedder

TSV_SQL = """
CREATE OR REPLACE FUNCTION tax_rates_tsv_update() RETURNS trigger AS $$
BEGIN
  NEW.tsv :=
    setweight(to_tsvector('portuguese',
      coalesce(NEW.tax_code,'') || ' ' || coalesce(NEW.tax_name,'') || ' ' ||
      coalesce(NEW.category_or_bracket,'') || ' ' || coalesce(NEW.uf::text,'') || ' ' ||
      coalesce(NEW.municipality,'')), 'A'::"char") ||
    setweight(to_tsvector('portuguese',
      coalesce(NEW.rate_text,'') || ' ' || coalesce(NEW.legal_basis,'') || ' ' ||
      coalesce(NEW.notes,'')), 'B'::"char");
  RETURN NEW;
END $$ LANGUAGE plpgsql;
DROP TRIGGER IF EXISTS trg_tax_rates_tsv ON tax_rates;
CREATE TRIGGER trg_tax_rates_tsv BEFORE INSERT OR UPDATE OF tax_code, tax_name,
  category_or_bracket, rate_text, legal_basis, notes, uf, municipality
  ON tax_rates FOR EACH ROW EXECUTE FUNCTION tax_rates_tsv_update();
UPDATE tax_rates SET tax_name = tax_name WHERE tsv IS NULL;
"""


def embed_text(row) -> str:  # type: ignore[no-untyped-def]
    sphere = {"federal": "Federal", "state": "Estadual", "municipal": "Municipal"}[row.sphere]
    place = " ".join(filter(None, [row.municipality, (row.uf or "").strip()]))
    return (
        f"{sphere} {place} — {row.tax_name} — {row.category_or_bracket}. "
        f"{row.rate_text} Base legal: {row.legal_basis}."
    )


def main() -> None:
    redo_all = "--all" in sys.argv
    cfg = get_settings()
    embedder = get_embedder(cfg)
    session = get_session_factory()()
    try:
        session.execute(text(TSV_SQL))
        session.commit()
        where = "" if redo_all else "WHERE embedding IS NULL"
        rows = session.execute(
            text(
                "SELECT id, sphere, uf, municipality, tax_name, category_or_bracket, "
                f"rate_text, legal_basis FROM tax_rates {where} ORDER BY id"
            )
        ).all()
        for start in range(0, len(rows), 8):
            batch = rows[start : start + 8]
            vectors = embedder.embed([embed_text(r) for r in batch])
            for row, vec in zip(batch, vectors, strict=True):
                session.execute(
                    text("UPDATE tax_rates SET embedding = CAST(:e AS vector) WHERE id = :i"),
                    {"e": str(vec), "i": row.id},
                )
            session.commit()
            print(f"embedded {start + len(batch)}/{len(rows)}", flush=True)
        total = session.execute(
            text("SELECT count(*), count(embedding), count(tsv) FROM tax_rates")
        ).one()
        print(f"tax_rates total={total[0]} com_embedding={total[1]} com_tsv={total[2]}")
    finally:
        session.close()


if __name__ == "__main__":
    main()
