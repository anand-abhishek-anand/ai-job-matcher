from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://jobs:jobs@localhost:5432/jobs"

    # Gemini (free tier). The google-genai SDK reads GEMINI_API_KEY from the environment.
    llm_model: str | None = None    # None = app/llm.py DEFAULT_MODEL
    judge_model: str | None = None  # None = same as llm_model
    agent_effort: str = "medium"    # low | medium | high | xhigh | max
    max_agent_steps: int = 8

    # Local ONNX models via fastembed (small enough for a 512 MB container)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    model_cache_dir: str = "/models"
    embed_doc_chars: int = 1000     # description chars embedded per job (cost grows with length)
    embed_batch_size: int = 8       # small batches avoid padding everything to the longest doc
    warm_models: bool = True

    # Retrieval
    retrieval_candidates: int = 50  # per-retriever depth fed into RRF
    rerank_top: int = 30            # fused candidates re-scored by the cross-encoder
    rerank_doc_chars: int = 400     # description chars per candidate (cost grows with length)
    rrf_k: int = 60
    hnsw_ef_search: int = 100

    # Guard rails for a public demo
    daily_chat_limit: int = 50
    daily_resume_limit: int = 10
    admin_token: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
