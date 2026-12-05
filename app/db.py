from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import get_settings

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
_pool: ConnectionPool | None = None


def init_db() -> None:
    """Create the extension and tables. Idempotent; must run before the pool opens
    because register_vector() needs the `vector` type to exist."""
    with psycopg.connect(get_settings().database_url, autocommit=True) as conn:
        conn.execute(SCHEMA_PATH.read_text())


def _configure(conn: psycopg.Connection) -> None:
    register_vector(conn)


def get_pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        _pool = ConnectionPool(
            get_settings().database_url,
            min_size=1,
            max_size=10,
            kwargs={"row_factory": dict_row, "autocommit": True},
            configure=_configure,
            open=True,
        )
    return _pool


@contextmanager
def connection() -> Iterator[psycopg.Connection]:
    with get_pool().connection() as conn:
        yield conn


@lru_cache
def supports_iterative_scan() -> bool:
    """pgvector >= 0.8 can keep scanning HNSW until enough rows pass the WHERE filter."""
    with connection() as conn:
        row = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
    if not row:
        return False
    major, minor, *_ = (int(p) for p in row["extversion"].split("."))
    return (major, minor) >= (0, 8)
