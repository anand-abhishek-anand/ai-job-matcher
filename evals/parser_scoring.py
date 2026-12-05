"""Field-level scoring of a parsed resume against a hand-labeled gold JSON (pure functions).

A field counts as correct when:
  * scalar text (name, email, phone, location): normalized match (fuzzy ratio >= 0.85;
    phone compares digits only)
  * total_years_experience: within +/- 1 year
  * list fields (skills, certifications, experience, education): F1 >= 0.8 against gold
Both sides empty/null counts as correct (the parser correctly found nothing).
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any, Callable, Dict, List, Optional

SCALAR_FIELDS = ["name", "email", "phone", "location"]
LIST_FIELDS = ["skills", "certifications", "experience", "education"]
ALL_FIELDS = SCALAR_FIELDS + ["total_years_experience"] + LIST_FIELDS
LIST_F1_THRESHOLD = 0.8


def norm(s: Any) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w@+#./ ]", " ", str(s or "").lower())).strip()


def similar(a: Any, b: Any, threshold: float = 0.85) -> bool:
    a, b = norm(a), norm(b)
    if not a or not b:
        return a == b
    return a == b or SequenceMatcher(None, a, b).ratio() >= threshold


def _digits(s: Any) -> str:
    return re.sub(r"\D", "", str(s or ""))[-10:]


def scalar_correct(field: str, pred: Any, gold: Any) -> bool:
    if field == "phone":
        return _digits(pred) == _digits(gold)
    if field == "email":
        return norm(pred) == norm(gold)
    return similar(pred, gold)


def years_correct(pred: Optional[float], gold: Optional[float]) -> bool:
    if pred is None or gold is None:
        return pred is None and gold is None
    return abs(float(pred) - float(gold)) <= 1.0


def _exp_match(p: dict, g: dict) -> bool:
    return similar(p.get("company"), g.get("company"), 0.8) and similar(p.get("title"), g.get("title"), 0.7)


def _edu_match(p: dict, g: dict) -> bool:
    return similar(p.get("institution"), g.get("institution"), 0.8)


def _str_match(p: Any, g: Any) -> bool:
    return similar(p, g, 0.9)


MATCHERS: Dict[str, Callable[[Any, Any], bool]] = {
    "skills": _str_match, "certifications": _str_match,
    "experience": _exp_match, "education": _edu_match,
}


def list_f1(pred: List[Any], gold: List[Any], match: Callable[[Any, Any], bool]) -> float:
    pred, gold = list(pred or []), list(gold or [])
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    unused = list(range(len(gold)))
    tp = 0
    for p in pred:  # greedy one-to-one matching
        for gi in unused:
            if match(p, gold[gi]):
                tp += 1
                unused.remove(gi)
                break
    if tp == 0:
        return 0.0
    precision, recall = tp / len(pred), tp / len(gold)
    return 2 * precision * recall / (precision + recall)


def score_resume(pred: dict, gold: dict) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for f in SCALAR_FIELDS:
        ok = scalar_correct(f, pred.get(f), gold.get(f))
        out[f] = {"correct": ok, "score": float(ok)}
    ok = years_correct(pred.get("total_years_experience"), gold.get("total_years_experience"))
    out["total_years_experience"] = {"correct": ok, "score": float(ok)}
    for f in LIST_FIELDS:
        f1 = list_f1(pred.get(f), gold.get(f), MATCHERS[f])
        out[f] = {"correct": f1 >= LIST_F1_THRESHOLD, "score": round(f1, 3)}
    return out
