"""Step 2 of the retrieval eval: build graded relevance labels (qrels) by pooling.

For each query, the top --depth results from every retrieval mode are pooled and each
(query, job) pair is graded 0-3 by an LLM judge using a fixed rubric. Pooling over all
systems keeps the labels from favoring any one system. Resumable: already-labeled queries
are skipped. Spot-check a sample of labels by hand and note the agreement rate.

  python -m evals.label --depth 20
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from pydantic import BaseModel

from app import llm, store
from app.retrieval import MODES, search

DATA = Path(__file__).parent / "data"
QUERIES, QRELS = DATA / "queries.jsonl", DATA / "qrels.jsonl"

RUBRIC = """You are grading search results for a job-matching engine.
Grade each job for how well it satisfies the job seeker's query:
3 = excellent: right role/field and seniority, and meets every explicit constraint (location, remote, salary)
2 = relevant: right role/field; minor mismatch (adjacent seniority, or one soft constraint unclear)
1 = marginal: related field, but a different role or it violates an explicit constraint
0 = irrelevant
Judge only from the text shown. Return a grade for every job id listed."""


class Grade(BaseModel):
    job_id: int
    grade: int


class Grades(BaseModel):
    grades: List[Grade]


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def pool(query: str, depth: int) -> list[int]:
    ids: list[int] = []
    for mode in MODES:
        for j in search(query, mode=mode, limit=depth).jobs:
            if j["id"] not in ids:
                ids.append(j["id"])
    return ids


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--depth", type=int, default=20)
    args = p.parse_args()

    queries = load_jsonl(QUERIES)
    done = {r["qid"] for r in load_jsonl(QRELS)}
    judge = llm.judge_model()
    with QRELS.open("a", encoding="utf-8") as out:
        for q in queries:
            if q["qid"] in done:
                continue
            ids = pool(q["query"], args.depth)
            jobs = store.get_jobs(ids)
            listing = "\n\n".join(
                f"[job_id={j['id']}] {j['title']} | {j['company']} | {j['location']} | "
                f"level={j['experience_level']} | remote={j['remote']} | "
                f"salary={j['salary_min']}-{j['salary_max']}\n{' '.join((j['description'] or '').split())[:700]}"
                for j in jobs
            )
            grades = llm.parse(
                Grades,
                model=judge,
                system=RUBRIC,
                messages=[{"role": "user", "content": f"<query>{q['query']}</query>\n\n<jobs>\n{listing}\n</jobs>"}],
            )
            graded = {g.job_id: max(0, min(3, g.grade)) for g in grades.grades if g.job_id in ids}
            for jid in ids:  # anything the judge skipped counts as unjudged -> 0
                out.write(json.dumps({"qid": q["qid"], "job_id": jid, "grade": graded.get(jid, 0)}) + "\n")
            out.flush()
            rel = sum(1 for g in graded.values() if g >= 2)
            print(f"{q['qid']}: pooled {len(ids)}, relevant {rel}", flush=True)


if __name__ == "__main__":
    main()
