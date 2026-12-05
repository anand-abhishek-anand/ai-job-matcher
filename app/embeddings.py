"""Local embedding + cross-encoder models (ONNX via fastembed, no PyTorch)."""
from __future__ import annotations

import threading
from functools import lru_cache
from typing import Iterable

import numpy as np

from app.config import get_settings

# bge models expect this instruction on queries (not on passages).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# ONNX Runtime already uses every core for one call. Concurrent calls from FastAPI's
# threadpool oversubscribe the CPU and slow down far more than running them in turn.
_infer_lock = threading.Lock()


@lru_cache
def _embedder():
    from fastembed import TextEmbedding

    s = get_settings()
    return TextEmbedding(model_name=s.embedding_model, cache_dir=s.model_cache_dir)


@lru_cache
def _reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    s = get_settings()
    return TextCrossEncoder(model_name=s.reranker_model, cache_dir=s.model_cache_dir)


def warm() -> None:
    embed_query("warm up")
    rerank("warm up", ["warm up"])


def embed_passages(texts: Iterable[str], batch_size: int | None = None) -> list[np.ndarray]:
    bs = batch_size or get_settings().embed_batch_size
    with _infer_lock:
        return list(_embedder().embed(list(texts), batch_size=bs))


def embed_query(text: str) -> np.ndarray:
    with _infer_lock:
        return next(iter(_embedder().embed([QUERY_PREFIX + text])))


def rerank(query: str, documents: list[str]) -> list[float]:
    if not documents:
        return []
    with _infer_lock:
        return [float(s) for s in _reranker().rerank(query, documents)]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / denom) if denom else 0.0


def job_document(job: dict, max_desc_chars: int | None = None) -> str:
    """Text used for both passage embeddings and cross-encoder scoring.
    Default length (embedding text) comes from settings.embed_doc_chars."""
    if max_desc_chars is None:
        max_desc_chars = get_settings().embed_doc_chars
    parts = [job.get("title") or ""]
    if job.get("company"):
        parts.append(f"at {job['company']}")
    head = " ".join(parts)
    meta = []
    if job.get("location"):
        meta.append(f"Location: {job['location']}")
    if job.get("experience_level"):
        meta.append(f"Level: {job['experience_level']}")
    if job.get("skills"):
        meta.append(f"Skills: {job['skills']}")
    desc = (job.get("description") or "")[:max_desc_chars]
    return f"{head}. {'. '.join(meta)}. {desc}".strip()
