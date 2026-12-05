"""Job ingestion with incremental index updates.

  python -m app.ingest load  --csv data/postings.csv [--limit 20000]
  python -m app.ingest embed [--batch 256]
  python -m app.ingest sample          # load + embed the bundled sample jobs

`load` upserts on external_id and only touches rows whose content hash changed;
changed rows get embedding = NULL. `embed` then embeds only rows with a NULL
embedding, so re-running ingestion on a refreshed CSV re-embeds only new or edited
postings. The full-text index (generated tsvector column) updates automatically.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

from app import embeddings
from app.db import connection, init_db

# Column names in the Kaggle "LinkedIn Job Postings" dataset (postings.csv), with
# fallbacks so other job CSVs work too.
ALIASES = {
    "external_id": ["job_id", "id", "job_posting_id"],
    "title": ["title", "job_title"],
    "company": ["company_name", "company"],
    "location": ["location", "job_location"],
    "description": ["description", "job_description"],
    "skills": ["skills_desc", "skills", "job_skills"],
    "experience_level": ["formatted_experience_level", "experience_level"],
    "work_type": ["formatted_work_type", "work_type"],
    "remote": ["remote_allowed", "remote"],
    "min_salary": ["min_salary"],
    "max_salary": ["max_salary"],
    "med_salary": ["med_salary"],
    "pay_period": ["pay_period"],
    "currency": ["currency"],
    "url": ["job_posting_url", "url", "application_url"],
    "posted_at": ["listed_time", "original_listed_time", "posted_at"],
}
PERIOD_MULTIPLIER = {"HOURLY": 2080, "DAILY": 260, "WEEKLY": 52, "BIWEEKLY": 26, "MONTHLY": 12, "YEARLY": 1}

UPSERT_SQL = """
INSERT INTO jobs (external_id, title, company, location, description, skills, experience_level,
                  work_type, remote, salary_min, salary_max, currency, url, posted_at, content_hash)
VALUES (%(external_id)s, %(title)s, %(company)s, %(location)s, %(description)s, %(skills)s,
        %(experience_level)s, %(work_type)s, %(remote)s, %(salary_min)s, %(salary_max)s,
        %(currency)s, %(url)s, %(posted_at)s, %(content_hash)s)
ON CONFLICT (external_id) DO UPDATE SET
    title = EXCLUDED.title, company = EXCLUDED.company, location = EXCLUDED.location,
    description = EXCLUDED.description, skills = EXCLUDED.skills,
    experience_level = EXCLUDED.experience_level, work_type = EXCLUDED.work_type,
    remote = EXCLUDED.remote, salary_min = EXCLUDED.salary_min, salary_max = EXCLUDED.salary_max,
    currency = EXCLUDED.currency, url = EXCLUDED.url, posted_at = EXCLUDED.posted_at,
    content_hash = EXCLUDED.content_hash, embedding = NULL, updated_at = now()
WHERE jobs.content_hash IS DISTINCT FROM EXCLUDED.content_hash
"""


def _pick(row: dict, field: str) -> str | None:
    for col in ALIASES[field]:
        val = row.get(col)
        if val is not None and str(val).strip() not in ("", "nan", "NaN", "None"):
            return str(val).strip()
    return None


def _num(val: str | None) -> float | None:
    try:
        return float(val) if val is not None else None
    except ValueError:
        return None


def _timestamp(val: str | None) -> datetime | None:
    if not val:
        return None
    num = _num(val)
    if num is not None:  # epoch seconds or milliseconds
        return datetime.fromtimestamp(num / 1000 if num > 1e11 else num, tz=timezone.utc)
    try:
        return datetime.fromisoformat(val.replace("Z", "+00:00"))
    except ValueError:
        return None


def normalize_row(row: dict) -> dict | None:
    external_id, title, desc = _pick(row, "external_id"), _pick(row, "title"), _pick(row, "description")
    if not (external_id and title and desc):
        return None
    mult = PERIOD_MULTIPLIER.get((_pick(row, "pay_period") or "").upper(), 1)
    lo, hi, med = (_num(_pick(row, f)) for f in ("min_salary", "max_salary", "med_salary"))
    lo, hi = lo or med, hi or med
    remote_raw = (_pick(row, "remote") or "").lower()
    job = {
        "external_id": external_id,
        "title": title,
        "company": _pick(row, "company"),
        "location": _pick(row, "location"),
        "description": desc,
        "skills": _pick(row, "skills"),
        "experience_level": _pick(row, "experience_level"),
        "work_type": _pick(row, "work_type"),
        "remote": remote_raw in ("1", "1.0", "true", "yes", "remote"),
        "salary_min": lo * mult if lo else None,
        "salary_max": hi * mult if hi else None,
        "currency": _pick(row, "currency"),
        "url": _pick(row, "url"),
        "posted_at": _timestamp(_pick(row, "posted_at")),
    }
    hash_src = "\x1f".join(str(job[k] or "") for k in ("title", "company", "location", "description", "skills", "experience_level"))
    job["content_hash"] = hashlib.sha256(hash_src.encode()).hexdigest()
    return job


def read_csv(path: Path, limit: int | None = None) -> Iterator[dict]:
    csv.field_size_limit(2**31 - 1)
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        n = 0
        for row in csv.DictReader(f):
            job = normalize_row(row)
            if job:
                yield job
                n += 1
                if limit and n >= limit:
                    return


def upsert_jobs(jobs: Iterable[dict], batch_size: int = 1000) -> int:
    total, batch = 0, []
    with connection() as conn:
        for job in jobs:
            batch.append(job)
            if len(batch) >= batch_size:
                total += _flush(conn, batch)
                batch = []
        if batch:
            total += _flush(conn, batch)
    return total


def _flush(conn, batch: list[dict]) -> int:
    with conn.cursor() as cur:
        cur.executemany(UPSERT_SQL, batch)
    print(f"  upserted batch of {len(batch)}", flush=True)
    return len(batch)


def embed_pending(batch_size: int = 256, max_rows: int | None = None) -> int:
    done, t0 = 0, time.perf_counter()
    while True:
        with connection() as conn:
            rows = conn.execute(
                """SELECT id, title, company, location, description, skills, experience_level
                   FROM jobs WHERE embedding IS NULL ORDER BY id LIMIT %s""",
                (batch_size,),
            ).fetchall()
            if not rows:
                break
            vecs = embeddings.embed_passages([embeddings.job_document(r) for r in rows])
            with conn.cursor() as cur:
                cur.executemany(
                    "UPDATE jobs SET embedding = %s WHERE id = %s",
                    [(v, r["id"]) for v, r in zip(vecs, rows)],
                )
        done += len(rows)
        rate = done / max(time.perf_counter() - t0, 1e-6)
        print(f"  embedded {done} jobs ({rate:.1f}/s)", flush=True)
        if max_rows and done >= max_rows:
            break
    return done


def upsert_and_embed_one(row: dict) -> int:
    """Incremental single-job update used by the admin API."""
    job = normalize_row(row)
    if not job:
        raise ValueError("job needs at least job_id, title and description")
    upsert_jobs([job])
    with connection() as conn:
        row = conn.execute(
            """SELECT id, title, company, location, description, skills, experience_level,
                      embedding IS NULL AS pending
               FROM jobs WHERE external_id = %s""",
            (job["external_id"],),
        ).fetchone()
        if row["pending"]:
            vec = embeddings.embed_passages([embeddings.job_document(row)])[0]
            conn.execute("UPDATE jobs SET embedding = %s WHERE id = %s", (vec, row["id"]))
    return row["id"]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    load = sub.add_parser("load")
    load.add_argument("--csv", required=True, type=Path)
    load.add_argument("--limit", type=int)
    load.add_argument("--no-embed", action="store_true", help="skip the embed step")
    emb = sub.add_parser("embed")
    emb.add_argument("--batch", type=int, default=256)
    sub.add_parser("sample")
    args = p.parse_args(argv)

    init_db()
    if args.cmd == "sample":
        args.cmd, args.csv, args.limit, args.no_embed = "load", Path("data/sample_jobs.csv"), None, False
    if args.cmd == "load":
        if not args.csv.exists():
            sys.exit(f"CSV not found: {args.csv}")
        print(f"Loading {args.csv} ...")
        n = upsert_jobs(read_csv(args.csv, args.limit))
        print(f"Processed {n} rows (unchanged rows are skipped by the upsert).")
        if not args.no_embed:
            print("Embedding new/changed jobs ...")
            print(f"Embedded {embed_pending()} jobs.")
    elif args.cmd == "embed":
        print(f"Embedded {embed_pending(args.batch)} jobs.")


if __name__ == "__main__":
    main()
