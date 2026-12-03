from __future__ import annotations

from typing import Any

from sqlalchemy import or_, text
from sqlalchemy.orm import Session, joinedload

from app.models import Provision
from app.rag.query import analyze_query, strip_accents, tokenize
from app.rag.types import CorpusDocument, Hit


class PostgresStore:
    def __init__(self, session: Session) -> None:
        self.session = session

    def search_fts(self, query: str, source: str, limit: int) -> list[Hit]:
        analysis = analyze_query(query)
        boost_terms = _boost_terms(analysis.articles, analysis.phrases)
        source_clause = ""
        params: dict[str, object] = {
            "limit": limit,
            "raw_query": query,
            "boost_terms": boost_terms,
        }
        if source not in {"all", ""}:
            source_clause = "AND s.code = :source_code"
            params["source_code"] = source
        sql = text(
            f"""
            SELECT
                p.id,
                p.citation_path,
                p.body,
                p.official_url,
                p.heading,
                p.artigo,
                p.paragrafo,
                p.inciso,
                p.alinea,
                p.status,
                s.code AS source_code,
                s.title AS source_title,
                (
                    ts_rank_cd(
                        p.search_vector,
                        websearch_to_tsquery('portuguese', :raw_query)
                    )
                    + CASE
                        WHEN :boost_terms <> ''
                        THEN ts_rank_cd(
                            p.search_vector,
                            websearch_to_tsquery('simple', :boost_terms)
                        )
                        ELSE 0
                      END
                ) AS fts_rank
            FROM provisions p
            JOIN legal_sources s ON s.id = p.source_id
            WHERE (
                p.search_vector @@ websearch_to_tsquery('portuguese', :raw_query)
                OR (
                    :boost_terms <> ''
                    AND p.search_vector @@ websearch_to_tsquery('simple', :boost_terms)
                )
            )
            {source_clause}
            ORDER BY fts_rank DESC, p.id
            LIMIT :limit
            """
        )
        rows = [dict(row) for row in self.session.execute(sql, params).mappings().all()]
        or_query = _fallback_or_query(query)
        if or_query:
            or_params = dict(params)
            or_params["or_query"] = or_query
            or_sql = text(
                f"""
                SELECT
                    p.id,
                    p.citation_path,
                    p.body,
                    p.official_url,
                    p.heading,
                    p.artigo,
                    p.paragrafo,
                    p.inciso,
                    p.alinea,
                    p.status,
                    s.code AS source_code,
                    s.title AS source_title,
                    ts_rank_cd(
                        p.search_vector,
                        to_tsquery('portuguese', :or_query)
                    ) AS fts_rank
                FROM provisions p
                JOIN legal_sources s ON s.id = p.source_id
                WHERE p.search_vector @@ to_tsquery('portuguese', :or_query)
                {source_clause}
                ORDER BY fts_rank DESC, p.id
                LIMIT :limit
                """
            )
            or_rows = [
                dict(row) for row in self.session.execute(or_sql, or_params).mappings().all()
            ]
            rows = _merge_fts_rows(rows, or_rows, limit)
        hits = [_hit_from_row(row, fts_rank=float(row["fts_rank"])) for row in rows]
        return _boost_hits(hits, query)

    def search_vector(self, embedding: list[float], source: str, limit: int) -> list[Hit]:
        source_clause = ""
        params: dict[str, object] = {"limit": limit, "embedding": str(embedding)}
        if source not in {"all", ""}:
            source_clause = "AND s.code = :source_code"
            params["source_code"] = source
        sql = text(
            f"""
            SELECT
                p.id,
                p.citation_path,
                p.body,
                p.official_url,
                p.heading,
                p.artigo,
                p.paragrafo,
                p.inciso,
                p.alinea,
                p.status,
                s.code AS source_code,
                s.title AS source_title,
                1 - (p.embedding <=> CAST(:embedding AS vector)) AS vector_score
            FROM provisions p
            JOIN legal_sources s ON s.id = p.source_id
            WHERE p.embedding IS NOT NULL
              {source_clause}
            ORDER BY p.embedding <=> CAST(:embedding AS vector)
            LIMIT :limit
            """
        )
        rows = self.session.execute(sql, params).mappings().all()
        return [_hit_from_row(dict(row), vector_score=float(row["vector_score"])) for row in rows]

    def get_provision(self, provision_id: int) -> CorpusDocument | None:
        provision = (
            self.session.query(Provision)
            .options(joinedload(Provision.source))
            .filter(Provision.id == provision_id)
            .one_or_none()
        )
        if provision is None:
            return None
        return CorpusDocument(
            id=provision.id,
            source_code=provision.source.code,
            source_title=provision.source.title,
            citation_path=provision.citation_path,
            artigo=provision.artigo,
            body=provision.body,
            official_url=provision.official_url,
            heading=provision.heading,
            paragrafo=provision.paragrafo,
            inciso=provision.inciso,
            alinea=provision.alinea,
            status=provision.status,
        )

    def lookup(self, query: str, source: str, limit: int) -> list[Hit]:
        analysis = analyze_query(query)
        filters = [Provision.citation_path.ilike(f"%{query.strip()}%")]
        for article in analysis.articles:
            filters.append(Provision.artigo.ilike(f"%{article.replace('º', '')}%"))
            filters.append(Provision.citation_path.ilike(f"%Art. {article}%"))
        q = (
            self.session.query(Provision)
            .options(joinedload(Provision.source))
            .filter(or_(*filters))
        )
        if source not in {"all", ""}:
            q = q.filter(Provision.source.has(code=source))
        rows = q.order_by(Provision.citation_path).limit(limit).all()
        return [
            Hit(
                id=row.id,
                citation_path=row.citation_path,
                body=row.body,
                official_url=row.official_url,
                source_code=row.source.code,
                heading=row.heading,
                artigo=row.artigo,
                paragrafo=row.paragrafo,
                inciso=row.inciso,
                alinea=row.alinea,
                status=row.status,
                source_title=row.source.title,
                score=1.0,
                fts_rank=1.0,
            )
            for row in rows
        ]

    def fetch_defining_provisions(self, source: str = "LC-214-2025") -> list[Hit]:
        """Return LC 214/2025 Art. 1º (and caput of Art. 4º) by exact citation, not loose LIKE."""
        params: dict[str, object] = {}
        source_clause = "AND s.code = 'LC-214-2025'"
        if source not in {"all", "", "LC-214-2025"}:
            return []
        sql = text(
            f"""
            SELECT
                p.id,
                p.citation_path,
                p.body,
                p.official_url,
                p.heading,
                p.artigo,
                p.paragrafo,
                p.inciso,
                p.alinea,
                p.status,
                s.code AS source_code,
                s.title AS source_title
            FROM provisions p
            JOIN legal_sources s ON s.id = p.source_id
            WHERE (
                p.citation_path = 'LC 214/2025, Art. 1º'
                OR p.citation_path LIKE 'LC 214/2025, Art. 1º,%'
                OR p.citation_path = 'LC 214/2025, Art. 4º'
            )
            {source_clause}
            ORDER BY p.citation_path
            """
        )
        rows = self.session.execute(sql, params).mappings().all()
        return [_hit_from_row(dict(row), fts_rank=0.5, vector_score=0.0) for row in rows]

    # ------------------------------------------------------------------
    # tax_rates (alíquotas vigentes federais, estaduais e municipais)
    # ------------------------------------------------------------------
    _TAX_COLS = (
        "t.id, t.sphere, t.uf, t.municipality, t.tax_code, t.tax_name, "
        "t.category_or_bracket, t.rate_text, t.rate_numeric, t.legal_basis, "
        "t.source_url, t.effective_date, t.notes"
    )

    @staticmethod
    def _tax_scope(uf: str | None, municipality: str | None) -> tuple[str, dict[str, object]]:
        clause = (
            "(t.sphere = 'federal' "
            "OR (t.sphere = 'state' AND t.uf = :uf) "
            "OR (t.sphere = 'municipal' AND t.municipality IS NULL) "
            "OR (t.sphere = 'municipal' AND t.uf = :uf AND t.municipality = :mun))"
        )
        return clause, {"uf": uf, "mun": municipality}

    def tax_municipalities(self) -> list[tuple[str, str]]:
        try:
            rows = self.session.execute(
                text(
                    "SELECT DISTINCT municipality, uf FROM tax_rates WHERE municipality IS NOT NULL"
                )
            ).all()
        except Exception:  # noqa: BLE001 - tabela pode não existir em bancos antigos
            self.session.rollback()
            return []
        return [(str(r[0]), str(r[1]).strip()) for r in rows]

    def search_tax_fts(
        self, query: str, uf: str | None, municipality: str | None, limit: int
    ) -> list[dict[str, Any]]:
        or_query = _fallback_or_query(query)
        if not or_query:
            return []
        scope, params = self._tax_scope(uf, municipality)
        params.update({"or_query": or_query, "limit": limit})
        sql = text(
            f"""
            SELECT {self._TAX_COLS},
                   ts_rank_cd(t.tsv, to_tsquery('portuguese', :or_query)) AS fts_rank
            FROM tax_rates t
            WHERE t.tsv @@ to_tsquery('portuguese', :or_query) AND {scope}
            ORDER BY fts_rank DESC, t.id
            LIMIT :limit
            """
        )
        return [dict(r) for r in self.session.execute(sql, params).mappings().all()]

    def search_tax_vector(
        self, embedding: list[float], uf: str | None, municipality: str | None, limit: int
    ) -> list[dict[str, Any]]:
        scope, params = self._tax_scope(uf, municipality)
        params.update({"embedding": str(embedding), "limit": limit})
        sql = text(
            f"""
            SELECT {self._TAX_COLS},
                   1 - (t.embedding <=> CAST(:embedding AS vector)) AS vector_score
            FROM tax_rates t
            WHERE t.embedding IS NOT NULL AND {scope}
            ORDER BY t.embedding <=> CAST(:embedding AS vector)
            LIMIT :limit
            """
        )
        return [dict(r) for r in self.session.execute(sql, params).mappings().all()]

    def tax_rows_by_patterns(
        self,
        patterns: list[tuple[str, str]],
        uf: str | None,
        municipality: str | None,
    ) -> list[dict[str, Any]]:
        """Fetch rows by (tax_code, category ILIKE pattern) inside the UF/município scope."""
        scope, base = self._tax_scope(uf, municipality)
        out: list[dict[str, Any]] = []
        for index, (code, pattern) in enumerate(patterns):
            params = dict(base)
            params.update({"code": code, "pat": pattern})
            sql = text(
                f"""
                SELECT {self._TAX_COLS}
                FROM tax_rates t
                WHERE t.tax_code = :code AND t.category_or_bracket ILIKE :pat AND {scope}
                ORDER BY t.id
                """
            )
            out.extend(dict(r) for r in self.session.execute(sql, params).mappings().all())
            _ = index
        return out

    def count(self) -> int:
        return int(self.session.query(Provision).count())


def _merge_fts_rows(
    and_rows: list[dict[str, Any]],
    or_rows: list[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    """Keep AND matches and also surface OR matches (definition articles often miss query words)."""
    by_id: dict[int, dict[str, Any]] = {}
    for row in and_rows:
        item = dict(row)
        item["fts_rank"] = float(item["fts_rank"]) + 0.15
        by_id[int(item["id"])] = item
    for row in or_rows:
        item = dict(row)
        rnk = float(item["fts_rank"])
        existing = by_id.get(int(item["id"]))
        if existing is None:
            item["fts_rank"] = rnk
            by_id[int(item["id"])] = item
        else:
            existing["fts_rank"] = max(float(existing["fts_rank"]), rnk)
    return sorted(by_id.values(), key=lambda row: (-float(row["fts_rank"]), int(row["id"])))[:limit]


def _fallback_or_query(query: str) -> str:
    """Looser OR query when websearch AND-of-all-terms matches nothing."""
    stop = {
        "que",
        "qual",
        "para",
        "com",
        "uma",
        "uns",
        "das",
        "dos",
        "pelo",
        "pela",
        "como",
        "sobre",
        "segundo",
        "segund",
        "entre",
        "esta",
        "este",
        "isto",
        "isso",
        "pela",
        "pelo",
    }
    terms: list[str] = []
    seen: set[str] = set()
    for tok in tokenize(query):
        if len(tok) < 3 or tok in stop or tok in seen:
            continue
        seen.add(tok)
        terms.append(tok)
    return " | ".join(terms)


def _boost_terms(articles: tuple[str, ...], phrases: tuple[str, ...]) -> str:
    terms: list[str] = []
    for article in articles:
        terms.append(f'"{article}"')
        terms.append(f'"art {article}"')
    for phrase in phrases:
        terms.append(f'"{phrase}"')
    return " ".join(terms)


def _boost_hits(hits: list[Hit], query: str) -> list[Hit]:
    analysis = analyze_query(query)
    lowered = strip_accents(query).lower()
    for hit in hits:
        blob = strip_accents(hit.citation_path + " " + hit.body).lower()
        bonus = 0.0
        for article in analysis.articles:
            if article.lower().replace("º", "") in blob.replace("º", ""):
                bonus += 0.2
        for phrase in analysis.phrases:
            if strip_accents(phrase).lower() in blob:
                bonus += 0.15
        if "156-a" in lowered and "156-a" in blob:
            bonus += 0.25
        hit.fts_rank += bonus
        hit.score = hit.fts_rank
    hits.sort(key=lambda hit: hit.score, reverse=True)
    return hits


def _hit_from_row(
    row: dict[str, Any],
    *,
    fts_rank: float = 0.0,
    vector_score: float = 0.0,
) -> Hit:
    mapping = dict(row)
    score = fts_rank or vector_score
    return Hit(
        id=int(mapping["id"]),  # noqa: RUF023 — SQL row values are scalars
        citation_path=str(mapping["citation_path"]),
        body=str(mapping["body"]),
        official_url=str(mapping["official_url"]),
        source_code=str(mapping["source_code"]),
        heading=str(mapping["heading"]) if mapping.get("heading") else None,
        artigo=str(mapping.get("artigo") or ""),
        paragrafo=str(mapping["paragrafo"]) if mapping.get("paragrafo") else None,
        inciso=str(mapping["inciso"]) if mapping.get("inciso") else None,
        alinea=str(mapping["alinea"]) if mapping.get("alinea") else None,
        status=str(mapping.get("status") or "vigente"),
        source_title=str(mapping.get("source_title") or ""),
        score=float(score),
        fts_rank=float(fts_rank),
        vector_score=float(vector_score),
    )
