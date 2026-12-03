from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.corpus import load_fixture_corpora
from app.deps import QueryService
from app.rag.memory_store import MemoryStore, documents_from_parsed
from app.rag.query import strip_accents

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.json"


@dataclass
class EvalCaseResult:
    id: str
    question: str
    expect_refusal: bool
    refused: bool
    retrieval_hit: bool
    citation_present: bool
    refusal_correct: bool
    answer_preview: str


@dataclass
class EvalReport:
    total: int
    retrieval_hit_rate: float
    citation_presence_rate: float
    refusal_accuracy: float
    cases: list[EvalCaseResult]


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise TypeError("questions.json must contain a list")
    return data


def build_offline_service() -> QueryService:
    settings = get_settings()
    docs = documents_from_parsed(load_fixture_corpora(), settings.embedding_dim)
    store = MemoryStore(docs, embedding_dim=settings.embedding_dim)
    return QueryService(store, settings)


def _haystack(result: object) -> str:
    parts = [getattr(result, "answer", "")]
    for cite in getattr(result, "citations", []):
        parts.append(cite.citation_path)
        parts.append(cite.excerpt)
    return strip_accents(" ".join(parts)).lower()


def evaluate_case(service: QueryService, case: dict[str, Any]) -> EvalCaseResult:
    source = str(case.get("expected_source") or "all")
    if source == "any":
        source = "all"
    result = service.query(str(case["question"]), source)
    raw_expected = case.get("expected_citations", [])
    if not isinstance(raw_expected, list):
        raw_expected = []
    expected = [strip_accents(str(item)).lower() for item in raw_expected]
    haystack = _haystack(result)
    retrieval_hit = True
    if expected and not case["expect_refusal"]:
        retrieval_hit = any(token in haystack for token in expected)
    citation_present = bool(result.citations) or bool(re.search(r"\[\d+\]", result.answer))
    if case["expect_refusal"]:
        citation_present = True
    refusal_correct = bool(result.refused) == bool(case["expect_refusal"])
    return EvalCaseResult(
        id=str(case["id"]),
        question=str(case["question"]),
        expect_refusal=bool(case["expect_refusal"]),
        refused=result.refused,
        retrieval_hit=retrieval_hit,
        citation_present=citation_present if not result.refused else True,
        refusal_correct=refusal_correct,
        answer_preview=result.answer[:220],
    )


def run_evals(service: QueryService | None = None) -> EvalReport:
    service = service or build_offline_service()
    cases = [evaluate_case(service, case) for case in load_questions()]
    in_scope = [case for case in cases if not case.expect_refusal]
    retrieval_hit_rate = _mean([case.retrieval_hit for case in in_scope])
    citation_presence_rate = _mean(
        [case.citation_present for case in in_scope if not case.refused] or [True]
    )
    refusal_accuracy = _mean([case.refusal_correct for case in cases])
    return EvalReport(
        total=len(cases),
        retrieval_hit_rate=retrieval_hit_rate,
        citation_presence_rate=citation_presence_rate,
        refusal_accuracy=refusal_accuracy,
        cases=cases,
    )


def _mean(values: list[bool]) -> float:
    if not values:
        return 0.0
    return sum(1.0 if value else 0.0 for value in values) / len(values)


def main() -> int:
    parser = argparse.ArgumentParser(description="Avaliação offline da RAG da Reforma Tributária.")
    parser.add_argument("--json", action="store_true", help="Imprime o relatório em JSON.")
    args = parser.parse_args()
    report = run_evals()
    if args.json:
        print(json.dumps(asdict(report), ensure_ascii=False, indent=2))
    else:
        print(
            f"casos={report.total}  hit-rate={report.retrieval_hit_rate:.2f}  "
            f"citações={report.citation_presence_rate:.2f}  recusa={report.refusal_accuracy:.2f}"
        )
        for case in report.cases:
            flag = "ok" if (case.retrieval_hit and case.refusal_correct) else "FAIL"
            print(f"  [{flag}] {case.id} recusa={case.refused} hit={case.retrieval_hit}")
    return 0 if report.refusal_accuracy >= 0.8 and report.retrieval_hit_rate >= 0.8 else 1


if __name__ == "__main__":
    raise SystemExit(main())
