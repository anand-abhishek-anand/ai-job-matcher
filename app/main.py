from __future__ import annotations

import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import anthropic
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import embeddings, explain, ingest, llm, store
from app.agent.agent import run_turn
from app.config import get_settings
from app.db import init_db
from app.resume_parser import ResumeError, extract_text, parse_resume_text
from app.retrieval import MODES, SearchFilters, search
from app.schemas import ChatRequest, JobIn, PreferenceIn

log = logging.getLogger("jobmatch")
STATIC = Path(__file__).with_name("static")
MAX_UPLOAD_BYTES = 5 * 1024 * 1024


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    if get_settings().warm_models:
        threading.Thread(target=embeddings.warm, daemon=True).start()
    yield


app = FastAPI(title="AI Job-Matching Agent", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def current_user(x_user_id: str = Header(...)) -> str:
    if not store.user_exists(x_user_id):
        raise HTTPException(401, "Unknown user. Create a session first.")
    return x_user_id


def enforce_limit(uid: str, kind: str, limit: int) -> None:
    if store.count_today(uid, kind) >= limit:
        raise HTTPException(429, f"Daily {kind} limit ({limit}) reached for this demo.")


def llm_errors(fn):
    """Map LLM provider errors to useful HTTP responses."""
    from google.genai import errors as genai_errors

    try:
        return fn()
    except llm.LLMRefusal as e:
        raise HTTPException(422, str(e))
    except llm.LLMRateLimited as e:
        raise HTTPException(503, str(e))
    except genai_errors.APIError as e:
        log.exception("Gemini API error")
        if e.code in (401, 403) or (e.code == 400 and "API key" in str(e)):
            raise HTTPException(500, "Server is missing a valid GEMINI_API_KEY.")
        raise HTTPException(502, f"LLM error ({e.code}): {e.message}")
    except anthropic.AuthenticationError:
        raise HTTPException(500, "Server is missing a valid ANTHROPIC_API_KEY.")
    except anthropic.RateLimitError:
        raise HTTPException(503, "The LLM is rate limited right now; try again shortly.")
    except anthropic.APIStatusError as e:
        log.exception("Anthropic API error")
        detail = e.message if e.status_code == 400 else f"LLM error ({e.status_code})."
        raise HTTPException(502, detail)
    except anthropic.APIConnectionError:
        raise HTTPException(502, "Could not reach the LLM API.")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.post("/api/session")
def create_session():
    return {"user_id": store.create_user()}


@app.get("/api/search")
def api_search(
    q: str = Query(..., min_length=2, max_length=500),
    mode: str = Query("hybrid_rerank"),
    location: Optional[str] = None,
    remote_only: bool = False,
    experience_level: Optional[str] = None,
    min_salary: Optional[float] = None,
    limit: int = Query(10, ge=1, le=50),
    x_user_id: Optional[str] = Header(None),
):
    if mode not in MODES:
        raise HTTPException(400, f"mode must be one of {MODES}")
    t0 = time.perf_counter()
    res = search(q, SearchFilters(location, remote_only, experience_level, min_salary), mode=mode, limit=limit)
    latency = (time.perf_counter() - t0) * 1000
    uid = x_user_id if x_user_id and store.user_exists(x_user_id) else None
    store.log_query(uid, "search", q, latency, {"mode": mode, "n": len(res.jobs)})
    for j in res.jobs:
        j["description"] = (j["description"] or "")[:600]
    return {"jobs": res.jobs, "timings_ms": res.timings_ms}


@app.get("/api/jobs/{job_id}")
def api_job(job_id: int):
    job = store.get_job(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    return job


@app.post("/api/chat")
def api_chat(body: ChatRequest, uid: str = Depends(current_user)):
    enforce_limit(uid, "chat", get_settings().daily_chat_limit)
    try:
        return llm_errors(lambda: run_turn(uid, body.message, body.conversation_id))
    except LookupError:
        raise HTTPException(404, "conversation not found")


@app.get("/api/conversations")
def api_conversations(uid: str = Depends(current_user)):
    return store.list_conversations(uid)


@app.get("/api/conversations/{cid}")
def api_conversation(cid: str, uid: str = Depends(current_user)):
    conv = store.get_conversation(uid, cid)
    if not conv:
        raise HTTPException(404, "conversation not found")
    return {"id": cid, "transcript": conv["transcript"]}


@app.post("/api/resume")
async def api_resume(file: UploadFile = File(...), uid: str = Depends(current_user)):
    enforce_limit(uid, "resume", get_settings().daily_resume_limit)
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (max 5 MB).")
    try:
        text = extract_text(file.filename or "", data)
    except ResumeError as e:
        raise HTTPException(400, str(e))
    t0 = time.perf_counter()
    profile = llm_errors(lambda: parse_resume_text(text))
    store.save_profile(uid, profile.model_dump(), text)
    store.log_query(uid, "resume", file.filename, (time.perf_counter() - t0) * 1000)
    return {"profile": profile.model_dump()}


@app.get("/api/profile")
def api_profile(uid: str = Depends(current_user)):
    return {"profile": store.get_profile(uid), "preferences": store.get_memory(uid)}


@app.put("/api/preferences")
def api_set_preference(body: PreferenceIn, uid: str = Depends(current_user)):
    store.set_memory(uid, body.key, body.value)
    return {"preferences": store.get_memory(uid)}


@app.delete("/api/preferences/{key}")
def api_delete_preference(key: str, uid: str = Depends(current_user)):
    store.delete_memory(uid, key)
    return {"preferences": store.get_memory(uid)}


@app.get("/api/match/{job_id}")
def api_match(job_id: int, uid: str = Depends(current_user)):
    profile = store.get_profile(uid)
    if not profile:
        raise HTTPException(400, "Upload a resume first.")
    enforce_limit(uid, "explain", get_settings().daily_chat_limit)
    t0 = time.perf_counter()
    try:
        out = llm_errors(lambda: explain.explain(profile, job_id))
    except explain.NotFound:
        raise HTTPException(404, "job not found")
    store.log_query(uid, "explain", str(job_id), (time.perf_counter() - t0) * 1000)
    return {"comparison": out["comparison"], "explanation": out["explanation"]}


@app.post("/api/admin/jobs")
def api_upsert_job(body: JobIn, x_admin_token: Optional[str] = Header(None)):
    token = get_settings().admin_token
    if not token or x_admin_token != token:
        raise HTTPException(403, "admin token required")
    row = body.model_dump()
    if row.get("remote_allowed") is not None:
        row["remote_allowed"] = "1" if row["remote_allowed"] else "0"
    job_id = ingest.upsert_and_embed_one({k: v for k, v in row.items() if v is not None})
    return {"id": job_id}


@app.get("/api/stats")
def api_stats():
    return store.stats()
