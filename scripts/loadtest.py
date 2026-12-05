"""Measure end-to-end search latency against a running server.

  python scripts/loadtest.py --base http://localhost:8000 --n 300 --concurrency 8
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from pathlib import Path

import httpx

DEFAULT_QUERIES = [
    "senior backend engineer python kafka", "remote data analyst sql tableau",
    "entry level marketing coordinator", "icu registered nurse texas",
    "machine learning engineer nlp llm", "devops kubernetes terraform remote",
    "react frontend developer typescript", "financial analyst budgeting forecasting",
]


def load_queries() -> list[str]:
    path = Path(__file__).resolve().parent.parent / "evals" / "data" / "queries.jsonl"
    if path.exists():
        qs = [json.loads(line)["query"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if qs:
            return qs
    return DEFAULT_QUERIES


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://localhost:8000")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--mode", default="hybrid_rerank")
    args = p.parse_args()

    queries = load_queries()
    latencies: list[float] = []
    errors = 0
    sem = asyncio.Semaphore(args.concurrency)

    async with httpx.AsyncClient(base_url=args.base, timeout=60) as client:
        await client.get("/api/search", params={"q": "warm up", "mode": args.mode})

        async def one() -> None:
            nonlocal errors
            async with sem:
                t0 = time.perf_counter()
                r = await client.get("/api/search", params={"q": random.choice(queries), "mode": args.mode})
                latencies.append((time.perf_counter() - t0) * 1000)
                errors += r.status_code != 200

        t_start = time.perf_counter()
        await asyncio.gather(*(one() for _ in range(args.n)))
        wall = time.perf_counter() - t_start

    q = statistics.quantiles(latencies, n=100)
    print(f"{args.n} requests, concurrency {args.concurrency}, errors {errors}, {args.n / wall:.1f} req/s")
    print(f"p50 {q[49]:.0f} ms | p95 {q[94]:.0f} ms | p99 {q[98]:.0f} ms | max {max(latencies):.0f} ms")


if __name__ == "__main__":
    asyncio.run(main())
