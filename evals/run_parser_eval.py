"""Resume parser eval: field-level accuracy on hand-labeled resumes.

Put each test resume in evals/data/resumes/ as <name>.pdf|.docx|.txt with a matching
<name>.gold.json (same shape as app.schemas.ResumeProfile; only the scored fields matter).

  python -m evals.run_parser_eval
"""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from app.resume_parser import extract_text, parse_resume_text
from evals.parser_scoring import ALL_FIELDS, score_resume

DIR = Path(__file__).parent / "data" / "resumes"
RESULTS = Path(__file__).parent / "results"


def main() -> None:
    golds = sorted(DIR.glob("*.gold.json"))
    if not golds:
        raise SystemExit(f"No gold files in {DIR}")
    per_field = defaultdict(list)
    per_field_score = defaultdict(list)
    details = {}
    for gold_path in golds:
        stem = gold_path.name[: -len(".gold.json")]
        src = next((p for p in DIR.glob(stem + ".*") if not p.name.endswith(".gold.json")), None)
        if src is None:
            print(f"skip {stem}: no resume file")
            continue
        text = extract_text(src.name, src.read_bytes())
        pred = parse_resume_text(text).model_dump()
        scores = score_resume(pred, json.loads(gold_path.read_text(encoding="utf-8")))
        details[stem] = {"scores": scores, "pred": pred}
        for f, s in scores.items():
            per_field[f].append(s["correct"])
            per_field_score[f].append(s["score"])
        acc = sum(s["correct"] for s in scores.values()) / len(scores)
        print(f"{stem}: {acc:.0%} fields correct", flush=True)

    total = sum(len(v) for v in per_field.values())
    correct = sum(sum(v) for v in per_field.values())
    report = {
        "n_resumes": len(details),
        "field_level_accuracy": round(correct / total, 4) if total else None,
        "per_field_accuracy": {f: round(sum(per_field[f]) / len(per_field[f]), 3) for f in ALL_FIELDS if per_field[f]},
        "per_field_mean_score": {f: round(sum(per_field_score[f]) / len(per_field_score[f]), 3) for f in ALL_FIELDS if per_field_score[f]},
        "details": details,
    }
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"parser_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nField-level accuracy: {report['field_level_accuracy']:.1%} on {report['n_resumes']} resumes")
    for f, a in report["per_field_accuracy"].items():
        print(f"  {f:24s} {a:.0%}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
