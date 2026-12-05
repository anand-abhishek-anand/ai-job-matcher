CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS jobs (
    id               BIGSERIAL PRIMARY KEY,
    external_id      TEXT UNIQUE NOT NULL,
    title            TEXT NOT NULL,
    company          TEXT,
    location         TEXT,
    description      TEXT NOT NULL,
    skills           TEXT,
    experience_level TEXT,
    work_type        TEXT,
    remote           BOOLEAN,
    salary_min       NUMERIC,      -- annualized
    salary_max       NUMERIC,      -- annualized
    currency         TEXT,
    url              TEXT,
    posted_at        TIMESTAMPTZ,
    content_hash     TEXT NOT NULL,
    embedding        vector(384),  -- NULL = waiting to be (re-)embedded
    tsv              tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(skills, '')), 'B') ||
        setweight(to_tsvector('english', coalesce(company, '')), 'C') ||
        setweight(to_tsvector('english', left(coalesce(description, ''), 20000)), 'D')
    ) STORED,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS jobs_tsv_idx ON jobs USING GIN (tsv);
CREATE INDEX IF NOT EXISTS jobs_embedding_hnsw_idx ON jobs USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS jobs_pending_embedding_idx ON jobs (id) WHERE embedding IS NULL;

CREATE TABLE IF NOT EXISTS users (
    id         TEXT PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS profiles (
    user_id     TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    profile     JSONB NOT NULL,
    resume_text TEXT,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Persistent agent memory: user preferences that survive across conversations.
CREATE TABLE IF NOT EXISTS user_memory (
    user_id    TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    key        TEXT NOT NULL,
    value      TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, key)
);

CREATE TABLE IF NOT EXISTS conversations (
    id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id    TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    messages   JSONB NOT NULL DEFAULT '[]',  -- raw API message history (append-only)
    transcript JSONB NOT NULL DEFAULT '[]',  -- what the UI shows
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
ALTER TABLE conversations ADD COLUMN IF NOT EXISTS provider TEXT;  -- LLM provider that owns `messages`
CREATE INDEX IF NOT EXISTS conversations_user_idx ON conversations (user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS query_logs (
    id         BIGSERIAL PRIMARY KEY,
    user_id    TEXT,
    kind       TEXT NOT NULL,   -- search | chat | resume | explain
    query      TEXT,
    latency_ms REAL NOT NULL,
    meta       JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS query_logs_kind_time_idx ON query_logs (kind, created_at);
CREATE INDEX IF NOT EXISTS query_logs_user_time_idx ON query_logs (user_id, created_at);
