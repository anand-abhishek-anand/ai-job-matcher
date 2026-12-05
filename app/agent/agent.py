"""Tool-calling job-matching agent (manual loop over Gemini function calling).

Memory model:
  * Long-term: the user's resume profile + saved preferences (Postgres). Injected at the
    start of every user turn, so they carry across conversations.
  * Short-term: the conversation's raw message history (Postgres, append-only, stored in
    Gemini's native Content format).
"""
from __future__ import annotations

import json
import re
import time

from app import store
from app.agent.providers import get_adapter
from app.agent.tools import execute
from app.config import get_settings

SYSTEM_PROMPT = """You are JobMatch, a career assistant that helps candidates find and evaluate jobs \
from a database of real job postings.

How to work:
- Use tools for facts. Only mention jobs, salaries, requirements and companies that appear in tool
  results; never invent postings. If search returns nothing useful, say so and suggest a broader search.
- For "what fits me" questions, call recommend_jobs. For explicit searches, call search_jobs and pass
  the user's saved preferences as filters when they apply.
- Before calling a job a strong or weak fit for the user, call compare_resume_to_job and base the
  verdict on its matched/missing skills and experience fit.
- When the user states a lasting preference (location, remote, salary floor, seniority, target roles,
  industries or companies to avoid), save it with save_preference using the standard keys. When they
  change or broaden one, save the new value (e.g. preferred_location="Bengaluru or remote anywhere",
  remote_ok="true") instead of only deleting the old one, so the next conversation knows it. Saved
  preferences override the resume's location. When they correct their skills or experience, call
  update_profile.
- Refer to jobs as plain text "Title - Company [#id]" so the UI can link them. Never write markdown
  links or URLs for jobs.
- Address the user as "you"; never guess their gender.
- Be concise: short intro, then a bulleted shortlist with one line on why each job fits.
"""


def _user_context(uid: str) -> str:
    profile = store.get_profile(uid)
    prefs = store.get_memory(uid)
    if profile:
        brief = {k: profile.get(k) for k in ("name", "location", "summary", "total_years_experience",
                                              "skills", "desired_roles")}
        brief["recent_roles"] = [f"{e.get('title')} at {e.get('company')}" for e in profile.get("experience", [])[:3]]
    else:
        brief = None
    return (
        "<user_context>\n"
        f"resume_profile: {json.dumps(brief, ensure_ascii=False) if brief else 'none uploaded yet'}\n"
        f"saved_preferences: {json.dumps(prefs, ensure_ascii=False) if prefs else 'none'}\n"
        "</user_context>"
    )


def run_turn(uid: str, user_message: str, conversation_id: str | None = None) -> dict:
    s = get_settings()
    adapter = get_adapter()
    t0 = time.perf_counter()

    conv = store.get_conversation(uid, conversation_id) if conversation_id else None
    if conversation_id and conv is None:
        raise LookupError("conversation not found")
    if conv is None or (conv.get("provider") or adapter.name) != adapter.name:
        # New chat, or the history belongs to another LLM provider and can't be replayed.
        conversation_id = store.create_conversation(uid, adapter.name)
        conv = {"messages": [], "transcript": []}

    messages: list = list(conv["messages"])
    transcript: list = list(conv["transcript"])
    # Fresh profile/preferences ride along with each user turn; history stays append-only.
    messages.append(adapter.user_message([_user_context(uid), user_message]))
    transcript.append({"role": "user", "text": user_message})

    tool_calls: list[dict] = []
    reply = ""
    for _ in range(s.max_agent_steps):
        step = adapter.call(SYSTEM_PROMPT, messages, s.agent_effort)
        messages.append(step.message)
        if step.status == "refusal":
            reply = "Sorry, I can't help with that request."
            break
        if step.status == "pause":
            continue
        if step.status == "truncated":
            reply = step.text or "My answer was cut off. Please ask a narrower question."
            break
        if not step.tool_calls:
            reply = step.text
            break
        results = []
        for call in step.tool_calls:
            output, is_error = execute(uid, call.name, call.args)
            results.append((call, output, is_error))
            tool_calls.append({"name": call.name, "input": call.args, "error": is_error})
        messages.append(adapter.tool_results(results))
    else:
        reply = "I hit my tool-call limit for this turn. Ask me to continue and I'll pick up from here."

    job_ids = sorted({int(m) for m in re.findall(r"\[#(\d+)\]", reply)})
    transcript.append({"role": "assistant", "text": reply, "tool_calls": tool_calls, "job_ids": job_ids})
    store.save_conversation(conversation_id, messages, transcript)
    latency = (time.perf_counter() - t0) * 1000
    store.log_query(uid, "chat", user_message, latency,
                    {"tools": [t["name"] for t in tool_calls], "provider": adapter.name})
    return {
        "conversation_id": conversation_id,
        "reply": reply,
        "tool_calls": tool_calls,
        "job_ids": job_ids,
        "latency_ms": round(latency),
    }
