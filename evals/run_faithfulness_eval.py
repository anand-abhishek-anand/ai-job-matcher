"""LLM-as-judge faithfulness eval for match explanations.

For each test resume (evals/data/resumes/*.gold.json, used as the profile) the top-N
recommended jobs are explained by app.explain. A judge model then splits each explanation
into atomic claims and checks each against the exact context the explainer saw.
Faithfulness = supported claims / total claims.

  python -m evals.run_faithfulness_eval --jobs-per-resume 3
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import List

from pydantic import BaseModel

from app import explain, llm
from app.retrieval import search
from evals.metrics import mean

DIR = Path(__file__).parent / "data" / "resumes"
RESULTS = Path(__file__).parent / "results"

JUDGE_SYSTEM = """You audit AI-written job-match explanations for faithfulness.
Split the explanation into atomic factual claims (about the candidate, the job, or the
comparison). For each claim decide whether it is SUPPORTED by the context (directly stated,
or a correct inference from stated facts such as counting or comparing numbers) or
UNSUPPORTED (absent from or contradicted by the context). Advice and opinions phrased as
suggestions are not claims; skip them."""


class Claim(BaseModel):
    claim: str
    supported: bool
    evidence: str


class Judgement(BaseModel):
    claims: List[Claim]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--jobs-per-resume", type=int, default=3)
    args = p.parse_args()

    rows = []
    for gold in sorted(DIR.glob("*.gold.json")):
        profile = json.loads(gold.read_text(encoding="utf-8"))
        query = explain.profile_text(profile)
        for job in search(query, limit=args.jobs_per_resume).jobs:
            out = explain.explain(profile, job["id"])
            j = llm.parse(
                Judgement,
                model=llm.judge_model(),
                system=JUDGE_SYSTEM,
                messages=[{"role": "user", "content": f"<context>\n{out['context']}\n</context>\n\n<explanation>\n{out['explanation']}\n</explanation>"}],
            )
            n = len(j.claims)
            score = sum(c.supported for c in j.claims) / n if n else None
            rows.append({
                "resume": gold.name, "job_id": job["id"], "faithfulness": score, "n_claims": n,
                "unsupported": [c.model_dump() for c in j.claims if not c.supported],
                "explanation": out["explanation"],
            })
            print(f"{gold.name} x job {job['id']}: {score if score is None else f'{score:.0%}'} of {n} claims supported", flush=True)

    all_claims = sum(r["n_claims"] for r in rows)
    supported = sum(round((r["faithfulness"] or 0) * r["n_claims"]) for r in rows)
    report = {
        "n_explanations": len(rows),
        "mean_faithfulness": round(mean(r["faithfulness"] for r in rows) or 0, 4),
        "claim_level_faithfulness": round(supported / all_claims, 4) if all_claims else None,
        "fully_faithful_rate": round(mean(float(r["faithfulness"] == 1.0) for r in rows if r["faithfulness"] is not None) or 0, 4),
        "rows": rows,
    }
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / f"faithfulness_{datetime.now():%Y%m%d_%H%M%S}.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nMean faithfulness {report['mean_faithfulness']:.1%} over {len(rows)} explanations; "
          f"{report['fully_faithful_rate']:.0%} fully faithful. Saved {out_path}")


if __name__ == "__main__":
    main()
