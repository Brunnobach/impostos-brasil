from __future__ import annotations

import pytest

from app.rag.rrf import reciprocal_rank_fusion


def test_rrf_prefers_documents_ranked_high_in_both_lists() -> None:
    fts = [10, 20, 30]
    vec = [10, 30, 40]
    fused = reciprocal_rank_fusion([fts, vec], k=60)
    assert fused[0][0] == 10
    scores = dict(fused)
    assert scores[10] > scores[20]
    assert scores[10] > scores[40]


def test_rrf_score_formula() -> None:
    fused = reciprocal_rank_fusion([[1], [1]], k=60)
    assert fused == [(1, 1 / 61 + 1 / 61)]


def test_rrf_rejects_non_positive_k() -> None:
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[1]], k=0)
