"""Step 3 of the retrieval eval: score each retrieval mode against the qrels.

Reports nDCG@10, Recall@20, MRR@10 (relevant = grade >= 2) and search latency per mode.

  python -m evals.run_retrieval_eval
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from app.retrieval import MODES, search
from evals.label import QRELS, QUERIES, load_jsonl
from evals.metrics import mean, mrr_at_k, ndcg_at_k, percentile, recall_at_k

RESULTS = Path(__file__).parent / "results"


def main() -> None:
    queries = {q["qid"]: q for q in load_jsonl(QUERIES)}
    qrels: dict[str, dict[int, int]] = defaultdict(dict)
    for r in load_jsonl(QRELS):
        qrels[r["qid"]][r["job_id"]] = r["grade"]
    qids = [qid for qid in queries if qid in qrels]
    if not qids:
        raise SystemExit("No labeled queries. Run evals.generate_queries and evals.label first.")

    search("warm up", mode="hybrid_rerank", limit=5)  # load models before timing
    report = {"n_queries": len(qids), "modes": {}}
    for mode in MODES:
        ndcg, rec, mrr, lat = [], [], [], []
        for qid in qids:
            t0 = time.perf_counter()
            ranked = [j["id"] for j in search(queries[qid]["query"], mode=mode, limit=20).jobs]
            lat.append((time.perf_counter() - t0) * 1000)
            ndcg.append(ndcg_at_k(ranked, qrels[qid], 10))
            rec.append(recall_at_k(ranked, qrels[qid], 20))
            mrr.append(mrr_at_k(ranked, qrels[qid], 10))
        report["modes"][mode] = {
            "ndcg@10": round(mean(ndcg) or 0, 4),
            "recall@20": round(mean(rec) or 0, 4),
            "mrr@10": round(mean(mrr) or 0, 4),
            "p50_ms": round(percentile(lat, 50), 1),
            "p95_ms": round(percentile(lat, 95), 1),
            "queries_with_relevant": sum(v is not None for v in ndcg),
        }

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"retrieval_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\n{len(qids)} labeled queries\n")
    print("| mode | nDCG@10 | Recall@20 | MRR@10 | p50 ms | p95 ms |")
    print("|---|---|---|---|---|---|")
    for mode, m in report["modes"].items():
        print(f"| {mode} | {m['ndcg@10']:.3f} | {m['recall@20']:.1%} | {m['mrr@10']:.3f} | {m['p50_ms']} | {m['p95_ms']} |")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
