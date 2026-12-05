"""Bake the ONNX models into the Docker image so containers start fast and offline."""
import os

from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

cache = os.environ.get("MODEL_CACHE_DIR", "/models")
TextEmbedding(os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"), cache_dir=cache)
TextCrossEncoder(os.environ.get("RERANKER_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2"), cache_dir=cache)
print("models cached in", cache)
