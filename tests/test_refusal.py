from __future__ import annotations

from app.config import REFUSAL_MESSAGE
from app.rag.generate import run_query, should_refuse
from app.rag.types import RetrievalResult


def test_out_of_scope_questions_are_refused(service) -> None:
    result = service.query("Quantos dias de férias a CLT garante ao trabalhador?")
    assert result.refused is True
    assert result.answer.startswith("Não encontrei base legal suficiente nos textos indexados")
    assert result.citations == []


def test_in_scope_split_payment_is_answered(service) -> None:
    result = service.query("O que é o split payment?")
    assert result.refused is False
    assert "Não encontrei base legal suficiente" not in result.answer
    assert result.citations
    assert any("31" in cite.citation_path for cite in result.citations)


def test_should_refuse_on_low_confidence() -> None:
    empty = RetrievalResult(hits=[], mode="fts", confidence=0.0, analysis_out_of_scope=False)
    assert should_refuse(empty, 0.18) is True
    weak = RetrievalResult(hits=[], mode="fts", confidence=0.02, analysis_out_of_scope=False)
    assert should_refuse(weak, 0.18) is True


def test_run_query_refusal_uses_canonical_message(store, settings) -> None:
    question = "O que a Lei Maria da Penha estabelece sobre medidas protetivas?"
    result = run_query(store, question, settings=settings)
    assert result.refused
    assert result.answer == REFUSAL_MESSAGE
