"""Rank fusion (pure functions, no DB/model imports, so they are easy to unit test)."""
from __future__ import annotations

from typing import Hashable, Sequence


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Hashable]], k: int = 60
) -> list[tuple[Hashable, float]]:
    """Combine ranked lists: score(d) = sum over lists of 1 / (k + rank_d).

    Ties are broken by first appearance so the output is deterministic.
    """
    scores: dict[Hashable, float] = {}
    first_seen: dict[Hashable, int] = {}
    order = 0
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
            if doc not in first_seen:
                first_seen[doc] = order
                order += 1
    return sorted(scores.items(), key=lambda item: (-item[1], first_seen[item[0]]))
