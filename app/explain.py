"""Profile-vs-job comparison and grounded natural-language match explanations."""
from __future__ import annotations

import json

from app import embeddings, llm, store
from app.matching import compare_skills, experience_fit, match_score


class NotFound(LookupError):
    pass


def profile_text(profile: dict) -> str:
    roles = ", ".join(f"{e.get('title')} at {e.get('company')}" for e in profile.get("experience", [])[:5])
    return ". ".join(
        p for p in [
            profile.get("summary") or "",
            f"Target roles: {', '.join(profile.get('desired_roles') or [])}" if profile.get("desired_roles") else "",
            f"Skills: {', '.join(profile.get('skills') or [])}",
            f"Experience: {roles}" if roles else "",
        ] if p
    )


def compare(profile: dict, job_id: int) -> dict:
    job = store.get_job(job_id, with_embedding=True)
    if not job:
        raise NotFound(f"job {job_id} not found")
    job_text = embeddings.job_document(job, max_desc_chars=20000)
    skills = compare_skills(profile.get("skills") or [], job_text)
    job_vec = job.get("embedding")
    if job_vec is None:
        job_vec = embeddings.embed_passages([embeddings.job_document(job)])[0]
    elif hasattr(job_vec, "to_numpy"):  # pgvector returns a Vector object
        job_vec = job_vec.to_numpy()
    profile_vec = embeddings.embed_passages([profile_text(profile)])[0]
    semantic = round(embeddings.cosine(profile_vec, job_vec), 3)
    return {
        "job_id": job["id"],
        "job_title": job["title"],
        "company": job["company"],
        "match_score": match_score(skills["skill_coverage"], semantic),
        "semantic_similarity": semantic,
        **skills,
        "experience_fit": experience_fit(profile.get("total_years_experience"), job.get("experience_level")),
    }


EXPLAIN_SYSTEM = """You explain how well a candidate fits a job.
Use ONLY facts from the provided job posting, candidate profile and computed comparison.
Never claim the candidate has a skill or experience that is not in their profile, and never
state job requirements that are not in the posting. If something is unknown, say so.
Write 4-6 short bullet points: strongest matches, gaps, experience fit, and one concrete
suggestion. Address the candidate as "you" (never "he" or "she"). No preamble."""


def explain(profile: dict, job_id: int) -> dict:
    comparison = compare(profile, job_id)
    job = store.get_job(job_id)
    payload = (
        f"<job_posting>\n{embeddings.job_document(job, max_desc_chars=6000)}\n</job_posting>\n"
        f"<candidate_profile>\n{json.dumps(profile, ensure_ascii=False)}\n</candidate_profile>\n"
        f"<comparison>\n{json.dumps(comparison)}\n</comparison>"
    )
    text = llm.complete(system=EXPLAIN_SYSTEM, prompt=payload, effort="low")
    return {"comparison": comparison, "explanation": text, "context": payload}
