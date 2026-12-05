"""IR metrics (pure functions). Grades are graded relevance: 0 = irrelevant ... 3 = perfect."""
from __future__ import annotations

import math
from typing import Dict, Hashable, Optional, Sequence

Qrels = Dict[Hashable, int]


def dcg(gains: Sequence[float]) -> float:
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranked: Sequence[Hashable], qrels: Qrels, k: int) -> Optional[float]:
    """None when the query has no relevant documents (excluded from the mean)."""
    ideal = dcg(sorted((g for g in qrels.values() if g > 0), reverse=True)[:k])
    if ideal == 0:
        return None
    return dcg([qrels.get(d, 0) for d in ranked[:k]]) / ideal


def recall_at_k(ranked: Sequence[Hashable], qrels: Qrels, k: int, threshold: int = 2) -> Optional[float]:
    relevant = {d for d, g in qrels.items() if g >= threshold}
    if not relevant:
        return None
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def mrr_at_k(ranked: Sequence[Hashable], qrels: Qrels, k: int, threshold: int = 2) -> Optional[float]:
    if not any(g >= threshold for g in qrels.values()):
        return None
    for i, d in enumerate(ranked[:k], start=1):
        if qrels.get(d, 0) >= threshold:
            return 1.0 / i
    return 0.0


def mean(values) -> Optional[float]:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile, p in [0, 100]."""
    if not values:
        return 0.0
    xs = sorted(values)
    pos = (len(xs) - 1) * p / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)
