"""Hybrid retrieval: Postgres full-text (lexical) + pgvector (dense), fused with RRF,
then re-ranked with a cross-encoder.

Modes (used by the eval suite to compare configurations):
  lexical        - full-text search only
  vector         - dense retrieval only
  hybrid         - RRF(lexical, vector)
  hybrid_rerank  - RRF candidates re-scored by the cross-encoder (default)
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from app import embeddings, store
from app.config import get_settings
from app.db import connection, supports_iterative_scan
from app.fusion import reciprocal_rank_fusion

MODES = ("lexical", "vector", "hybrid", "hybrid_rerank")
_executor = ThreadPoolExecutor(max_workers=8)


@dataclass
class SearchFilters:
    location: str | None = None
    remote_only: bool = False
    experience_level: str | None = None
    min_salary: float | None = None

    def sql(self) -> tuple[str, dict]:
        clauses, params = [], {}
        if self.location:
            clauses.append("location ILIKE %(f_loc)s")
            params["f_loc"] = f"%{self.location}%"
        if self.remote_only:
            clauses.append("remote IS TRUE")
        if self.experience_level:
            clauses.append("experience_level ILIKE %(f_exp)s")
            params["f_exp"] = f"%{self.experience_level}%"
        if self.min_salary:
            clauses.append("coalesce(salary_max, salary_min) >= %(f_sal)s")
            params["f_sal"] = self.min_salary
        return ("".join(f" AND {c}" for c in clauses), params)


@dataclass
class SearchResult:
    jobs: list[dict]
    timings_ms: dict = field(default_factory=dict)


def lexical_search(query: str, filters: SearchFilters, k: int) -> list[tuple[int, float]]:
    # plainto_tsquery ANDs every term, which returns nothing for long natural-language
    # queries. Rewrite it as an OR query and let ts_rank_cd do the ranking.
    where, params = filters.sql()
    sql = f"""
        WITH q AS (
            SELECT to_tsquery('english',
                   replace(plainto_tsquery('english', %(q)s)::text, ' & ', ' | ')) AS query
        )
        SELECT j.id, ts_rank_cd(j.tsv, q.query, 32) AS score
        FROM jobs j, q
        WHERE numnode(q.query) > 0 AND j.tsv @@ q.query {where}
        ORDER BY score DESC, j.id
        LIMIT %(k)s
    """
    with connection() as conn:
        rows = conn.execute(sql, {"q": query, "k": k, **params}).fetchall()
    return [(r["id"], float(r["score"])) for r in rows]


def vector_search(query: str, filters: SearchFilters, k: int, query_vec=None) -> list[tuple[int, float]]:
    vec = query_vec if query_vec is not None else embeddings.embed_query(query)
    where, params = filters.sql()
    sql = f"""
        SELECT id, 1 - (embedding <=> %(v)s) AS score
        FROM jobs
        WHERE embedding IS NOT NULL {where}
        ORDER BY embedding <=> %(v)s
        LIMIT %(k)s
    """
    s = get_settings()
    with connection() as conn, conn.transaction():
        conn.execute(f"SET LOCAL hnsw.ef_search = {int(max(s.hnsw_ef_search, k))}")
        if where and supports_iterative_scan():
            conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        rows = conn.execute(sql, {"v": vec, "k": k, **params}).fetchall()
    return [(r["id"], float(r["score"])) for r in rows]


def search(
    query: str,
    filters: SearchFilters | None = None,
    mode: str = "hybrid_rerank",
    limit: int = 10,
    candidates: int | None = None,
) -> SearchResult:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    filters = filters or SearchFilters()
    s = get_settings()
    depth = max(candidates or s.retrieval_candidates, limit)
    timings: dict[str, float] = {}
    t0 = time.perf_counter()

    if mode == "lexical":
        ranked = lexical_search(query, filters, limit)
        timings["lexical"] = _ms(t0)
    elif mode == "vector":
        ranked = vector_search(query, filters, limit)
        timings["vector"] = _ms(t0)
    else:
        lex_f = _executor.submit(_timed, lexical_search, query, filters, depth)
        vec_f = _executor.submit(_timed, vector_search, query, filters, depth)
        (lex, timings["lexical"]), (vec, timings["vector"]) = lex_f.result(), vec_f.result()
        fused = reciprocal_rank_fusion([[i for i, _ in lex], [i for i, _ in vec]], k=s.rrf_k)
        ranked = [(int(i), sc) for i, sc in fused[:depth]]

    if mode == "hybrid_rerank" and ranked:
        t1 = time.perf_counter()
        head, tail = ranked[: s.rerank_top], ranked[s.rerank_top :]
        cand_jobs = store.get_jobs([i for i, _ in head])
        scores = embeddings.rerank(query, [embeddings.job_document(j, s.rerank_doc_chars) for j in cand_jobs])
        reranked = sorted(zip([j["id"] for j in cand_jobs], scores), key=lambda x: -x[1])
        # Candidates beyond rerank_top keep their fused order, below every re-ranked one.
        ranked = reranked + [(i, None) for i, _ in tail]
        timings["rerank"] = _ms(t1)

    ranked = ranked[:limit]
    jobs = store.get_jobs([i for i, _ in ranked])
    score_by_id = dict(ranked)
    for j in jobs:
        sc = score_by_id[j["id"]]
        j["score"] = round(sc, 4) if sc is not None else None
    timings["total"] = _ms(t0)
    return SearchResult(jobs=jobs, timings_ms=timings)


def _timed(fn, *args):
    t = time.perf_counter()
    out = fn(*args)
    return out, _ms(t)


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)
