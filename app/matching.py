"""Deterministic resume-vs-job comparison (skill overlap + experience fit).

Kept free of DB/model imports so it can be unit tested. The agent's compare tool adds a
semantic similarity score on top of this and hands the result to the LLM, so its
explanations are grounded in computed facts rather than free recall.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable

from app.skills_vocab import ALIASES, KNOWN_SKILLS

_VARIANTS: dict[str, set[str]] = {s: {s} for s in KNOWN_SKILLS}
for alias, canon in ALIASES.items():
    if len(alias) > 2:  # very short aliases ("go", "ts", "ml") are too ambiguous to search for
        _VARIANTS.setdefault(canon, {canon}).add(alias)

# Rough years of experience implied by LinkedIn-style seniority labels.
LEVEL_YEARS = {
    "internship": (0, 1), "entry": (0, 2), "associate": (1, 4),
    "mid-senior": (3, 10), "director": (8, 30), "executive": (10, 40),
}


def normalize_skill(skill: str) -> str:
    s = re.sub(r"\s+", " ", skill.strip().lower())
    return ALIASES.get(s, s)


@lru_cache(maxsize=4096)
def _pattern(term: str) -> re.Pattern:
    return re.compile(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9+#])")


def skill_in_text(skill: str, text_lower: str) -> bool:
    if len(skill) < 2 and skill not in KNOWN_SKILLS:
        return False
    if len(skill) == 1:  # single-letter skills ("r") only count as standalone words in lists
        return re.search(r"(?:^|[\s,(/])" + re.escape(skill) + r"(?:[\s,)/]|$)", text_lower) is not None
    return any(_pattern(v).search(text_lower) for v in _VARIANTS.get(skill, {skill}))


def compare_skills(profile_skills: Iterable[str], job_text: str) -> dict:
    text = job_text.lower()
    profile = {normalize_skill(s) for s in profile_skills if s and s.strip()}
    job_skills = {k for k in KNOWN_SKILLS if skill_in_text(k, text)}
    matched = {p for p in profile if skill_in_text(p, text)}
    job_skills |= matched
    missing = job_skills - profile
    return {
        "matched_skills": sorted(matched),
        "missing_skills": sorted(missing),
        "job_skills_detected": sorted(job_skills),
        "skill_coverage": round(len(matched) / len(job_skills), 3) if job_skills else None,
    }


def experience_fit(years: float | None, level: str | None) -> dict:
    if years is None or not level:
        return {"fit": "unknown", "detail": "missing years of experience or job level"}
    key = next((k for k in LEVEL_YEARS if k in level.lower()), None)
    if key is None:
        return {"fit": "unknown", "detail": f"unrecognized level '{level}'"}
    lo, hi = LEVEL_YEARS[key]
    if years < lo:
        fit = "under"
    elif years > hi:
        fit = "over"
    else:
        fit = "good"
    return {"fit": fit, "detail": f"{years:g} years vs typical {lo}-{hi} for '{level}'"}


def match_score(skill_coverage: float | None, semantic_similarity: float | None) -> int | None:
    """Heuristic 0-100 score. bge cosine similarities for related texts sit roughly in
    0.5-0.9, so rescale that band to 0-1 before mixing with skill coverage."""
    parts, weights = [], []
    if skill_coverage is not None:
        parts.append(skill_coverage)
        weights.append(0.6)
    if semantic_similarity is not None:
        parts.append(min(max((semantic_similarity - 0.5) / 0.4, 0.0), 1.0))
        weights.append(0.4)
    if not parts:
        return None
    return round(100 * sum(p * w for p, w in zip(parts, weights)) / sum(weights))
