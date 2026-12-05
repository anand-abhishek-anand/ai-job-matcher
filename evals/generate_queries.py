"""Step 1 of the retrieval eval: draft realistic job-seeker queries.

Samples jobs from the DB for topical coverage and asks the LLM to write varied queries
(keywords, natural language, constraints, resume-style). Review evals/data/queries.jsonl by
hand afterwards: delete weak queries and add your own.

  python -m evals.generate_queries --n 100
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import List

from pydantic import BaseModel

from app import llm
from app.db import connection

OUT = Path(__file__).parent / "data" / "queries.jsonl"


class Query(BaseModel):
    query: str
    style: str  # keywords | natural | constrained | resume


class QueryBatch(BaseModel):
    queries: List[Query]


PROMPT = """Below are {k} job postings sampled from a job board. Write {k} realistic search queries
that job seekers might type into a job-matching assistant. Each query should be inspired by the
field of one posting, but must NOT copy its exact title or company: describe what the seeker wants.
Mix styles evenly:
- keywords: short keyword queries ("python data engineer airflow")
- natural: natural-language requests ("entry-level marketing role where I can do social media")
- constrained: include a location, remote, seniority or salary constraint
- resume: 2-3 sentences describing the seeker's background and what they want next

<postings>
{postings}
</postings>"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    random.seed(args.seed)

    with connection() as conn:
        rows = conn.execute(
            "SELECT id, title, company, location, left(description, 400) AS d FROM jobs "
            "WHERE embedding IS NOT NULL ORDER BY md5(id::text || %s) LIMIT %s",
            (str(args.seed), args.n),
        ).fetchall()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with OUT.open("w", encoding="utf-8") as f:
        for i in range(0, len(rows), args.batch):
            chunk = rows[i : i + args.batch]
            postings = "\n".join(
                f"- {r['title']} | {r['company']} | {r['location']} | {' '.join(r['d'].split())}" for r in chunk
            )
            batch = llm.parse(QueryBatch, messages=[{"role": "user", "content": PROMPT.format(k=len(chunk), postings=postings)}])
            for q in batch.queries:
                n += 1
                f.write(json.dumps({"qid": f"q{n:03d}", "query": q.query, "style": q.style}) + "\n")
            print(f"{n} queries written", flush=True)
    print(f"Wrote {OUT}. Review it before labeling.")


if __name__ == "__main__":
    main()
