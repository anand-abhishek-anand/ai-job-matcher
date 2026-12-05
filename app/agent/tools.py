"""Tools the job-matching agent can call. Each handler returns a JSON-serializable dict."""
from __future__ import annotations

import inspect
import json
from typing import Any, Callable

from app import store
from app.explain import NotFound, compare, profile_text
from app.matching import normalize_skill
from app.retrieval import SearchFilters, search

NULLABLE_STR = {"type": ["string", "null"]}
NULLABLE_NUM = {"type": ["number", "null"]}


def _schema(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


TOOLS: list[dict] = [
    {
        "name": "search_jobs",
        "description": (
            "Search the job database with hybrid keyword + semantic retrieval and cross-encoder "
            "re-ranking. Use for any explicit job search. Pass the user's saved preferences as "
            "filters when they apply. Returns job ids, titles, companies, locations, salary and a snippet."
        ),
        "input_schema": _schema({
            "query": {"type": "string", "description": "What to look for, e.g. 'senior backend engineer python kafka'"},
            "location": {**NULLABLE_STR, "description": "City/state/country substring, or null"},
            "remote_only": {"type": "boolean"},
            "experience_level": {**NULLABLE_STR, "description": "e.g. 'Entry level', 'Mid-Senior level', or null"},
            "min_salary": {**NULLABLE_NUM, "description": "Minimum annual salary, or null"},
            "limit": {"type": "integer", "description": "1-20, default 8"},
        }),
    },
    {
        "name": "recommend_jobs",
        "description": (
            "Recommend jobs for this user using their parsed resume profile and saved preferences "
            "(location, remote, salary floor, target roles). Use when the user asks what fits them."
        ),
        "input_schema": _schema({
            "extra_query": {**NULLABLE_STR, "description": "Optional extra focus, e.g. 'fintech'"},
            "limit": {"type": "integer", "description": "1-20, default 8"},
        }),
    },
    {
        "name": "get_job_details",
        "description": "Get the full posting for one job id (description, skills, salary, link).",
        "input_schema": _schema({"job_id": {"type": "integer"}}),
    },
    {
        "name": "compare_resume_to_job",
        "description": (
            "Compare the user's resume profile with a job: matched and missing skills, skill coverage, "
            "semantic similarity, experience-level fit and a heuristic 0-100 match score. "
            "Use before judging whether a job is a good fit."
        ),
        "input_schema": _schema({"job_id": {"type": "integer"}}),
    },
    {
        "name": "get_user_profile",
        "description": "Get the user's parsed resume profile and saved preferences.",
        "input_schema": _schema({}),
    },
    {
        "name": "update_profile",
        "description": (
            "Update the user's profile when they tell you about skills, experience or target roles "
            "that are missing or wrong. Use null / empty lists for fields you are not changing."
        ),
        "input_schema": _schema({
            "add_skills": {"type": "array", "items": {"type": "string"}},
            "remove_skills": {"type": "array", "items": {"type": "string"}},
            "desired_roles": {"type": ["array", "null"], "items": {"type": "string"}, "description": "Replaces the list"},
            "location": NULLABLE_STR,
            "total_years_experience": NULLABLE_NUM,
            "summary": NULLABLE_STR,
        }),
    },
    {
        "name": "save_preference",
        "description": (
            "Remember a lasting job-search preference across conversations. Standard keys: "
            "preferred_location, remote_only (true/false), min_salary (annual number), "
            "experience_level, target_roles, industries, avoid (companies/industries to exclude). "
            "Other short keys are allowed."
        ),
        "input_schema": _schema({"key": {"type": "string"}, "value": {"type": "string"}}),
    },
    {
        "name": "forget_preference",
        "description": "Delete a saved preference when the user says it no longer applies.",
        "input_schema": _schema({"key": {"type": "string"}}),
    },
]
for _t in TOOLS:
    _t["strict"] = True


# ---------- handlers ----------
def _job_card(job: dict, snippet_chars: int = 280) -> dict:
    desc = " ".join((job.get("description") or "").split())
    return {
        "job_id": job["id"],
        "title": job["title"],
        "company": job["company"],
        "location": job["location"],
        "remote": job["remote"],
        "experience_level": job["experience_level"],
        "salary": _salary(job),
        "score": job.get("score"),
        "snippet": desc[:snippet_chars] + ("..." if len(desc) > snippet_chars else ""),
    }


def _salary(job: dict) -> str | None:
    lo, hi = job.get("salary_min"), job.get("salary_max")
    if not lo and not hi:
        return None
    cur = job.get("currency") or "USD"
    return f"{cur} {float(lo or hi):,.0f}-{float(hi or lo):,.0f}/yr"


def _limit(n: Any) -> int:
    try:
        return max(1, min(int(n or 8), 20))
    except (TypeError, ValueError):
        return 8


def _filters_from_memory(mem: dict[str, str]) -> SearchFilters:
    def num(v):
        try:
            return float(str(v).replace(",", "").replace("$", "").lower().replace("k", "000"))
        except ValueError:
            return None

    loc = mem.get("preferred_location")
    # A broadened preference ("Bengaluru or remote") can't be expressed as one ILIKE filter;
    # leave location open and let ranking + the agent handle it.
    if loc and (" or " in loc.lower() or "remote" in loc.lower() or "anywhere" in loc.lower()):
        loc = None
    return SearchFilters(
        location=loc,
        remote_only=str(mem.get("remote_only", "")).lower() in ("true", "yes", "1"),
        experience_level=mem.get("experience_level"),
        min_salary=num(mem["min_salary"]) if mem.get("min_salary") else None,
    )


def search_jobs(uid: str, query: str, location=None, remote_only=False, experience_level=None,
                min_salary=None, limit=8) -> dict:
    filters = SearchFilters(location, bool(remote_only), experience_level, min_salary)
    res = search(query, filters, limit=_limit(limit))
    return {"count": len(res.jobs), "jobs": [_job_card(j) for j in res.jobs]}


def recommend_jobs(uid: str, extra_query=None, limit=8) -> dict:
    profile = store.get_profile(uid) or {}
    mem = store.get_memory(uid)
    query_parts = [
        mem.get("target_roles", ""),
        ", ".join(profile.get("desired_roles") or []),
        extra_query or "",
        profile_text(profile) if profile else "",
    ]
    query = ". ".join(p for p in query_parts if p).strip()
    if not query:
        return {"error": "No resume or target roles yet. Ask the user to upload a resume or describe the roles they want."}
    filters = _filters_from_memory(mem)
    res = search(query[:2000], filters, limit=_limit(limit))
    avoid = (mem.get("avoid") or "").lower()
    jobs = [j for j in res.jobs if not (avoid and j.get("company") and j["company"].lower() in avoid)]
    return {"query_used": query[:300], "filters_applied": filters.__dict__, "jobs": [_job_card(j) for j in jobs]}


def get_job_details(uid: str, job_id: int) -> dict:
    job = store.get_job(int(job_id))
    if not job:
        return {"error": f"No job with id {job_id}"}
    card = _job_card(job, snippet_chars=0)
    card.pop("snippet")
    card.update({
        "description": (job["description"] or "")[:6000],
        "skills": job["skills"],
        "work_type": job["work_type"],
        "url": job["url"],
        "posted_at": job["posted_at"].isoformat() if job["posted_at"] else None,
    })
    return card


def compare_resume_to_job(uid: str, job_id: int) -> dict:
    profile = store.get_profile(uid)
    if not profile:
        return {"error": "The user has not uploaded a resume yet."}
    try:
        return compare(profile, int(job_id))
    except NotFound as e:
        return {"error": str(e)}


def get_user_profile(uid: str) -> dict:
    return {"profile": store.get_profile(uid), "preferences": store.get_memory(uid)}


def update_profile(uid: str, add_skills=None, remove_skills=None, desired_roles=None, location=None,
                   total_years_experience=None, summary=None) -> dict:
    profile = store.get_profile(uid) or {"skills": [], "experience": [], "education": [],
                                         "certifications": [], "desired_roles": []}
    remove = {normalize_skill(s) for s in remove_skills or []}
    skills = [s for s in profile.get("skills", []) if normalize_skill(s) not in remove]
    have = {normalize_skill(s) for s in skills}
    skills += [s for s in add_skills or [] if normalize_skill(s) not in have]
    profile["skills"] = skills
    if desired_roles is not None:
        profile["desired_roles"] = desired_roles
    if location is not None:
        profile["location"] = location
    if total_years_experience is not None:
        profile["total_years_experience"] = total_years_experience
    if summary is not None:
        profile["summary"] = summary
    store.save_profile(uid, profile)
    return {"ok": True, "skills": profile["skills"], "desired_roles": profile.get("desired_roles")}


def save_preference(uid: str, key: str, value: str) -> dict:
    store.set_memory(uid, key, value)
    return {"ok": True, "preferences": store.get_memory(uid)}


def forget_preference(uid: str, key: str) -> dict:
    return {"ok": store.delete_memory(uid, key), "preferences": store.get_memory(uid)}


HANDLERS: dict[str, Callable[..., dict]] = {
    "search_jobs": search_jobs,
    "recommend_jobs": recommend_jobs,
    "get_job_details": get_job_details,
    "compare_resume_to_job": compare_resume_to_job,
    "get_user_profile": get_user_profile,
    "update_profile": update_profile,
    "save_preference": save_preference,
    "forget_preference": forget_preference,
}


def execute(uid: str, name: str, tool_input: dict) -> tuple[str, bool]:
    """Run a tool; returns (json_result, is_error)."""
    handler = HANDLERS.get(name)
    if handler is None:
        return json.dumps({"error": f"unknown tool {name}"}), True
    try:
        inspect.signature(handler).bind(uid, **tool_input)
    except TypeError as e:  # arguments don't match the tool's signature
        return json.dumps({"error": f"bad arguments: {e}"}), True
    try:
        result = handler(uid, **tool_input)
    except Exception as e:  # noqa: BLE001 - surface the failure to the model instead of crashing
        return json.dumps({"error": f"{type(e).__name__}: {e}"}), True
    return json.dumps(result, default=str), "error" in result
