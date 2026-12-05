"""Data access for users, profiles, memory, conversations, jobs and query logs."""
from __future__ import annotations

import secrets
import uuid
from typing import Any

from psycopg.types.json import Jsonb

from app.db import connection

JOB_COLUMNS = (
    "id, external_id, title, company, location, description, skills, experience_level, "
    "work_type, remote, salary_min, salary_max, currency, url, posted_at"
)


# ---------- users ----------
def create_user() -> str:
    uid = secrets.token_urlsafe(18)
    with connection() as conn:
        conn.execute("INSERT INTO users (id) VALUES (%s)", (uid,))
    return uid


def user_exists(uid: str) -> bool:
    with connection() as conn:
        return conn.execute("SELECT 1 FROM users WHERE id = %s", (uid,)).fetchone() is not None


# ---------- profiles ----------
def get_profile(uid: str) -> dict | None:
    with connection() as conn:
        row = conn.execute("SELECT profile FROM profiles WHERE user_id = %s", (uid,)).fetchone()
    return row["profile"] if row else None


def save_profile(uid: str, profile: dict, resume_text: str | None = None) -> None:
    with connection() as conn:
        conn.execute(
            """INSERT INTO profiles (user_id, profile, resume_text) VALUES (%s, %s, %s)
               ON CONFLICT (user_id) DO UPDATE
               SET profile = EXCLUDED.profile,
                   resume_text = COALESCE(EXCLUDED.resume_text, profiles.resume_text),
                   updated_at = now()""",
            (uid, Jsonb(profile), resume_text),
        )


# ---------- memory (persistent preferences) ----------
def get_memory(uid: str) -> dict[str, str]:
    with connection() as conn:
        rows = conn.execute(
            "SELECT key, value FROM user_memory WHERE user_id = %s ORDER BY key", (uid,)
        ).fetchall()
    return {r["key"]: r["value"] for r in rows}


def set_memory(uid: str, key: str, value: str) -> None:
    with connection() as conn:
        conn.execute(
            """INSERT INTO user_memory (user_id, key, value) VALUES (%s, %s, %s)
               ON CONFLICT (user_id, key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()""",
            (uid, key.strip().lower()[:64], value.strip()[:500]),
        )


def delete_memory(uid: str, key: str) -> bool:
    with connection() as conn:
        cur = conn.execute(
            "DELETE FROM user_memory WHERE user_id = %s AND key = %s", (uid, key.strip().lower())
        )
        return cur.rowcount > 0


# ---------- conversations ----------
def create_conversation(uid: str, provider: str | None = None) -> str:
    with connection() as conn:
        row = conn.execute(
            "INSERT INTO conversations (user_id, provider) VALUES (%s, %s) RETURNING id", (uid, provider)
        ).fetchone()
    return str(row["id"])


def get_conversation(uid: str, cid: str) -> dict | None:
    try:
        uuid.UUID(cid)
    except ValueError:
        return None
    with connection() as conn:
        return conn.execute(
            "SELECT id, provider, messages, transcript FROM conversations WHERE id = %s AND user_id = %s",
            (cid, uid),
        ).fetchone()


def save_conversation(cid: str, messages: list, transcript: list) -> None:
    with connection() as conn:
        conn.execute(
            "UPDATE conversations SET messages = %s, transcript = %s, updated_at = now() WHERE id = %s",
            (Jsonb(messages), Jsonb(transcript), cid),
        )


def list_conversations(uid: str, limit: int = 20) -> list[dict]:
    with connection() as conn:
        rows = conn.execute(
            """SELECT id, updated_at, transcript->0->>'text' AS first_message
               FROM conversations WHERE user_id = %s ORDER BY updated_at DESC LIMIT %s""",
            (uid, limit),
        ).fetchall()
    return [{**r, "id": str(r["id"])} for r in rows]


# ---------- jobs ----------
def get_jobs(ids: list[int]) -> list[dict]:
    """Fetch jobs, preserving the order of `ids`."""
    if not ids:
        return []
    with connection() as conn:
        rows = conn.execute(
            f"SELECT {JOB_COLUMNS} FROM jobs WHERE id = ANY(%s)", (list(ids),)
        ).fetchall()
    by_id = {r["id"]: r for r in rows}
    return [by_id[i] for i in ids if i in by_id]


def get_job(job_id: int, with_embedding: bool = False) -> dict | None:
    cols = JOB_COLUMNS + (", embedding" if with_embedding else "")
    with connection() as conn:
        return conn.execute(f"SELECT {cols} FROM jobs WHERE id = %s", (job_id,)).fetchone()


def job_counts() -> dict:
    with connection() as conn:
        return conn.execute(
            "SELECT count(*) AS total, count(embedding) AS embedded FROM jobs"
        ).fetchone()


# ---------- query logs / stats ----------
def log_query(uid: str | None, kind: str, query: str | None, latency_ms: float, meta: dict | None = None) -> None:
    with connection() as conn:
        conn.execute(
            "INSERT INTO query_logs (user_id, kind, query, latency_ms, meta) VALUES (%s, %s, %s, %s, %s)",
            (uid, kind, (query or "")[:1000], latency_ms, Jsonb(meta) if meta else None),
        )


def count_today(uid: str, kind: str) -> int:
    with connection() as conn:
        row = conn.execute(
            """SELECT count(*) AS n FROM query_logs
               WHERE user_id = %s AND kind = %s AND created_at > now() - interval '1 day'""",
            (uid, kind),
        ).fetchone()
    return int(row["n"])


def stats() -> dict[str, Any]:
    with connection() as conn:
        users = conn.execute("SELECT count(*) AS n FROM users").fetchone()["n"]
        active = conn.execute(
            "SELECT count(DISTINCT user_id) AS n FROM query_logs WHERE user_id IS NOT NULL"
        ).fetchone()["n"]
        by_kind = conn.execute(
            """SELECT kind, count(*) AS queries,
                      percentile_cont(0.5)  WITHIN GROUP (ORDER BY latency_ms) AS p50_ms,
                      percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_ms
               FROM query_logs GROUP BY kind ORDER BY kind"""
        ).fetchall()
    return {
        "users": users,
        "active_users": active,
        "jobs": job_counts(),
        "by_kind": [
            {**r, "p50_ms": round(r["p50_ms"] or 0, 1), "p95_ms": round(r["p95_ms"] or 0, 1)}
            for r in by_kind
        ],
    }
