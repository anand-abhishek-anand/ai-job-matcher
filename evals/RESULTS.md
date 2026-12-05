# Evaluation results (local run, 2026-12-05)

Setup: 5,000 real postings from the Kaggle LinkedIn Job Postings dataset, all embedded with
`BAAI/bge-small-en-v1.5`. LLM: Gemini free tier (`gemini-3.5-flash-lite` unless noted).
Hardware: 4-core Ryzen 5 3500U laptop, 6 GB RAM (Docker VM capped at ~3 GB).

## Retrieval (60 queries, pooled graded qrels)

Queries were LLM-drafted from sampled postings in four styles (keywords, natural language,
constrained, resume-style). The top 20 of every mode were pooled per query and graded 0-3 by an
LLM judge (relevant = grade >= 2). Judge: `gemini-3.6-flash` for 23 queries, then
`gemini-3.5-flash-lite` for the other 37 once the free tier's 20-requests/day cap on
`gemini-3.6-flash` was reached.

| mode | nDCG@10 | Recall@20 | MRR@10 |
|---|---|---|---|
| lexical (Postgres FTS) | 0.360 | 44.0% | 0.323 |
| vector (pgvector HNSW) | 0.737 | 83.9% | 0.757 |
| hybrid (RRF) | 0.618 | 77.6% | 0.599 |
| **hybrid + cross-encoder re-rank** | **0.796** | **85.4%** | **0.876** |

Observation: plain RRF scores below vector-only because the weak lexical list pulls it down;
the cross-encoder recovers this and gives the best result on every metric.

## Resume parser (20 labeled resumes, 180 fields)

Field-level accuracy **98.9%** (178/180). 3 hand-written resumes plus 17 synthetic resumes
(`evals/data/synthetic_resumes.py`) in TXT and DOCX, covering tables, two-column text, no
section headers, skills only in bullets, and mixed date styles. Misses: a new grad's experience
returned as null instead of 0, and "Dr." kept in a name.

## Explanation faithfulness (LLM-as-judge)

60 match explanations (20 resumes x top 3 jobs) were split into **440 atomic claims**:
**100%** supported by the context, and 60/60 explanations fully faithful. Caveat: the judge was
the same model as the explainer (the stronger model's daily quota was used up), so treat this
as an upper bound. Re-run with `JUDGE_MODEL=gemini-3.6-flash` on a fresh quota day.

## Latency (load test against the running API on the laptop above)

| endpoint / mode | concurrency | p50 | p95 | throughput | errors |
|---|---|---|---|---|---|
| search, vector | 4 | 202 ms | 418 ms | 17.9 req/s | 0/100 |
| search, hybrid | 4 | 934 ms | 2.8 s | 3.3 req/s | 0/100 |
| search, hybrid + re-rank | 1 | 3.1 s | 13.3 s | 0.2 req/s | 0/40 |
| resume parse (Gemini) | 1 | 5.9 s | 7.0 s | | |
| match explanation (Gemini) | 1 | 2.3 s | 3.3 s | | |
| agent chat turn (Gemini, tools) | 1 | 8.2 s | 18.9 s | | |

The laptop was under heavy memory pressure (300-600 MB free) during these runs, so CPU-bound
numbers, especially re-ranking, are pessimistic and noisy. Measure again on the deployed
instance.

## Functional checks

14/14 unit tests pass. An end-to-end smoke test covering all endpoints passed: four search modes,
filters, validation errors, resume upload, preferences, match and explanation, chat with tool
calls, cross-conversation memory, admin auth, and incremental single-job upsert becoming
searchable immediately.

Bugs found and fixed during this run:
1. Concurrent ONNX inference oversubscribed the CPU: two concurrent re-rank requests hit
   the 60 s client timeout. Inference is now serialized with a lock, and 4-way concurrent load
   completes with 0 errors.
2. Gemini network errors (DNS/connect) were not retried and returned HTTP 500, because the
   SDK raises `httpx2` exceptions, not `httpx` ones. They are now retried with backoff and
   mapped to 502.
