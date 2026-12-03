from __future__ import annotations

from collections import defaultdict


def reciprocal_rank_fusion(
    rankings: list[list[int]],
    *,
    k: int = 60,
) -> list[tuple[int, float]]:
    """Fuse ranked id lists with Reciprocal Rank Fusion.

    score(d) = sum_i 1 / (k + rank_i(d)), with rank starting at 1.
    Documents that appear in more lists, and higher in each list, win.
    """
    if k <= 0:
        raise ValueError("RRF k must be positive")
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        seen: set[int] = set()
        for rank, doc_id in enumerate(ranking, start=1):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)
