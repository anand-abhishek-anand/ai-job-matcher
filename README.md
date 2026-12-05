# AI Job-Matching Agent (RAG + Tool-Calling)

An LLM agent that matches candidates to jobs. It parses resumes into structured JSON, retrieves jobs with
hybrid keyword + vector search and cross-encoder re-ranking, and remembers each user's preferences
across conversations.

**Stack:** Python 3.11 · FastAPI · PostgreSQL 16 + pgvector · Google Gemini (free tier) or Claude,
switchable with one env var · fastembed (ONNX: bge-small embeddings, MiniLM cross-encoder) · Docker · Render

```
            ┌────────────── Web UI (static/index.html) ──────────────┐
            │  Chat  ·  Search  ·  Profile (resume, preferences)  · Stats │
            └────────────────────────────┬───────────────────────────┘
                                         │ FastAPI
        ┌──────────────────┬─────────────┴──────────┬───────────────────────┐
   Agent loop (Claude)   Hybrid retrieval        Resume parser            Match explainer
   8 tools, memory       FTS ─┐                  PDF/DOCX → text →        compare() facts →
                         pgvector ─┴► RRF ► cross-encoder   Claude structured     grounded bullets
                                                  output → Pydantic
        └──────────────────┴────────────── PostgreSQL + pgvector ───────────────────┘
          jobs (tsvector GIN + HNSW) · users · profiles · user_memory · conversations · query_logs
```

## Features

| Area | What it does | Code |
|---|---|---|
| Agent | Provider-agnostic manual tool-use loop (Gemini or Claude adapters in `app/agent/providers.py`), 8 tools: `search_jobs`, `recommend_jobs`, `get_job_details`, `compare_resume_to_job`, `get_user_profile`, `update_profile`, `save_preference`, `forget_preference` | `app/agent/` |
| Memory | Long-term: resume profile + preferences in Postgres, injected each turn. Short-term: append-only conversation history | `app/agent/agent.py`, `app/store.py` |
| Retrieval | Postgres full-text (weighted tsvector, `ts_rank_cd`) + pgvector HNSW cosine, fused with Reciprocal Rank Fusion, top-50 re-ranked by a cross-encoder; location/remote/level/salary filters | `app/retrieval.py` |
| Incremental index | Upsert by `external_id` + content hash; only new or edited postings are re-embedded; tsvector is a generated column | `app/ingest.py` |
| Resume parsing | PDF/DOCX/TXT → LLM structured output (JSON schema) → `ResumeProfile` Pydantic schema | `app/resume_parser.py`, `app/schemas.py` |
| Explanations | Deterministic skill/experience comparison, then an LLM explanation grounded only in those facts | `app/matching.py`, `app/explain.py` |
| Evals | Retrieval (nDCG@10, Recall@20, MRR, latency per mode), parser field accuracy, LLM-as-judge faithfulness | `evals/` |
| Ops | Docker Compose, Render blueprint, per-user daily limits, latency logging + `/api/stats` (p50/p95) | |

## Quick start (Docker)

1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/).
2. `cp .env.example .env` and set `GEMINI_API_KEY` (free at https://aistudio.google.com/apikey).
   To use Claude instead, set `LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY`.
3. Start Postgres and the app:
   ```bash
   docker compose up --build -d
   ```
4. Load the 24 bundled sample jobs:
   ```bash
   docker compose exec app python -m app.ingest sample
   ```
5. Open http://localhost:8000 (API docs at `/docs`).

### Load the real dataset

Download the **LinkedIn Job Postings** dataset from Kaggle (`arshkon/linkedin-job-postings`). Put
`postings.csv` in `./data/`, then run:

```bash
docker compose exec app python -m app.ingest load --csv data/postings.csv --limit 50000
```

Embedding runs on CPU at roughly 50–150 jobs/s, depending on your machine. Re-running `load` on a newer CSV
only re-embeds rows whose content changed (`python -m app.ingest embed` resumes an interrupted run).

## Evaluation

```bash
docker compose exec app python -m evals.generate_queries --n 100   # draft queries → review evals/data/queries.jsonl
docker compose exec app python -m evals.label --depth 20           # pooled LLM-graded qrels (0-3)
docker compose exec app python -m evals.run_retrieval_eval         # nDCG@10 / Recall@20 / MRR / latency per mode
docker compose exec app python -m evals.run_parser_eval            # field-level accuracy on evals/data/resumes
docker compose exec app python -m evals.run_faithfulness_eval      # LLM-as-judge faithfulness of explanations
python scripts/loadtest.py --base http://localhost:8000 --n 300 --concurrency 8
```

Methodology notes (worth knowing if an interviewer asks):
- **Relevance labels** use pooling: the top-20 results from all four retrieval modes are pooled, and an LLM
  judge grades each (query, job) pair on a fixed 0–3 rubric. Spot-check about 10% by hand and report the
  agreement rate. A pair counts as relevant at grade 2 or higher. Recall@20 is measured against the
  judged-relevant pool.
- **Parser accuracy:** a field counts as correct on a normalized/fuzzy match (years within ±1). List fields
  count as correct when F1 ≥ 0.8. Three synthetic resumes are included only to exercise the harness. Add
  real, hand-labeled resumes (`name.pdf` + `name.gold.json`) before quoting a number.
- **Lexical retrieval** uses Postgres full-text search with `ts_rank_cd`, a BM25-style ranker. It is not
  exact Okapi BM25.

Unit tests (no DB or API key needed): `pip install -r requirements-dev.txt && pytest`.

## Deploy to Render

1. Push this repo to GitHub.
2. In Render, choose **New → Blueprint** and select the repo. `render.yaml` creates the web service and a
   Postgres database (pgvector is available on Render Postgres).
3. Set `ANTHROPIC_API_KEY` in the service's environment.
4. Load jobs from your machine into Render's database using its **External Database URL**:
   ```bash
   docker compose run --rm -e DATABASE_URL="<external url>" app python -m app.ingest load --csv data/postings.csv --limit 20000
   ```

The free instance has 512 MB of RAM. The ONNX models use about 250 MB, which is why the app uses
fastembed instead of PyTorch. Free instances also sleep when idle, so the first request after a sleep is slow.

## Configuration

All settings live in `app/config.py` and can be overridden with environment variables: `LLM_MODEL`,
`JUDGE_MODEL`, `AGENT_EFFORT`, `RETRIEVAL_CANDIDATES`, `RRF_K`, `DAILY_CHAT_LIMIT`, `ADMIN_TOKEN`, and others.

**LLM providers.** The default is Gemini (`gemini-3.5-flash-lite`) on Google's free tier. Free-tier
limits are per minute and per day, and the client retries automatically on rate limits. Set
`LLM_MODEL=gemini-3.6-flash` for a stronger (still free) agent model. With `LLM_PROVIDER=anthropic`,
calls go to Claude (`claude-opus-5-5`) with server-side refusal fallbacks enabled. Each conversation
records which provider created it. If you switch providers, the next message starts a fresh chat;
saved preferences and the resume profile carry over.

## Privacy

On Gemini's **free tier, Google may use prompts and responses to improve its products**, and that
includes resume text. Use sample resumes or your own, not other people's, unless you switch to a paid
tier or to Claude. Sessions are anonymous random tokens kept in the browser. Resumes are stored in Postgres under that token
only. Before a public launch, add authentication and a data-deletion endpoint.
