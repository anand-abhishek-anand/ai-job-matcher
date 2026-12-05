"""Provider-agnostic LLM helpers.

LLM_PROVIDER=gemini (default, free tier) or anthropic. Two one-shot operations live here:
  parse(Model, system=..., messages=[...])  -> validated Pydantic instance (structured output)
  complete(system=..., prompt=...)          -> plain text
The tool-calling agent loop has per-provider adapters in app/agent/providers.py.
"""
from __future__ import annotations

import copy
import time
from functools import lru_cache

from app.config import get_settings

FALLBACK_BETA = "server-side-fallback-2026-07-01"
DEFAULT_MODELS = {"gemini": "gemini-3.5-flash-lite", "anthropic": "claude-opus-5-5"}
# Gemini thinking levels; map our effort names onto them.
GEMINI_THINKING = {"low": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high"}
GEMINI_BLOCKED = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION"}


class LLMRefusal(RuntimeError):
    pass


class LLMRateLimited(RuntimeError):
    pass


def provider() -> str:
    p = get_settings().llm_provider.lower()
    if p not in DEFAULT_MODELS:
        raise ValueError(f"LLM_PROVIDER must be one of {list(DEFAULT_MODELS)}")
    return p


def default_model() -> str:
    return get_settings().llm_model or DEFAULT_MODELS[provider()]


def judge_model() -> str:
    return get_settings().judge_model or default_model()


# ---------------- clients ----------------
@lru_cache
def anthropic_client():
    import anthropic

    return anthropic.Anthropic(max_retries=3)


@lru_cache
def gemini_client():
    from google import genai

    return genai.Client()  # reads GEMINI_API_KEY (or GOOGLE_API_KEY)


def gemini_call(**kwargs):
    """generate_content with retries on free-tier rate limits and transient errors."""
    from google.genai import errors

    delay = 4.0
    for attempt in range(4):
        try:
            return gemini_client().models.generate_content(**kwargs)
        except errors.APIError as e:
            if e.code not in (429, 500, 503) or attempt == 3:
                if e.code == 429:
                    raise LLMRateLimited("Gemini free-tier rate limit reached; try again in a minute.") from e
                raise
            time.sleep(delay)
            delay *= 2


def gemini_check(resp) -> None:
    cand = (resp.candidates or [None])[0]
    reason = getattr(getattr(cand, "finish_reason", None), "name", None) if cand else None
    block = getattr(getattr(resp, "prompt_feedback", None), "block_reason", None)
    if block or reason in GEMINI_BLOCKED:
        raise LLMRefusal("The model declined this request.")
    if reason == "MAX_TOKENS":
        raise RuntimeError("The model's answer was cut off (max tokens).")


def gemini_schema(schema: dict) -> dict:
    """Inline $defs/$ref and drop keywords Gemini's schema subset doesn't need."""
    schema = copy.deepcopy(schema)
    defs = schema.pop("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            ref = node.get("$ref")
            if ref and ref.startswith("#/$defs/"):
                return walk(copy.deepcopy(defs[ref.split("/")[-1]]))
            out = {}
            for k, v in node.items():
                if k == "properties":  # keys here are field names, not keywords: keep them all
                    out[k] = {name: walk(sub) for name, sub in v.items()}
                elif k not in ("title", "default"):
                    out[k] = walk(v)
            return out
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


def _user_text(messages: list[dict]) -> str:
    parts = []
    for m in messages:
        c = m["content"]
        parts.append(c if isinstance(c, str) else "\n".join(b.get("text", "") for b in c))
    return "\n\n".join(parts)


# ---------------- one-shot operations ----------------
def parse(output_format, *, model: str | None = None, system: str | None = None,
          messages: list[dict], max_tokens: int = 16000):
    """Structured output validated against a Pydantic model."""
    model = model or default_model()
    if provider() == "gemini":
        from google.genai import types

        resp = gemini_call(
            model=model,
            contents=_user_text(messages),
            config=types.GenerateContentConfig(
                system_instruction=system,
                response_mime_type="application/json",
                response_json_schema=gemini_schema(output_format.model_json_schema()),
                max_output_tokens=max_tokens,
            ),
        )
        gemini_check(resp)
        return output_format.model_validate_json(resp.text)

    kwargs = {"system": system} if system else {}
    resp = anthropic_client().messages.parse(
        model=model, max_tokens=max_tokens, output_format=output_format, messages=messages, **kwargs
    )
    if resp.stop_reason == "refusal":
        raise LLMRefusal("The model declined this request.")
    if resp.stop_reason == "max_tokens" or resp.parsed_output is None:
        raise RuntimeError(f"Structured output incomplete (stop_reason={resp.stop_reason}).")
    return resp.parsed_output


def complete(*, system: str, prompt: str, effort: str = "low", model: str | None = None,
             max_tokens: int = 4000) -> str:
    model = model or default_model()
    if provider() == "gemini":
        from google.genai import types

        resp = gemini_call(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system,
                max_output_tokens=max_tokens,
                thinking_config=types.ThinkingConfig(thinking_level=GEMINI_THINKING.get(effort, "low")),
            ),
        )
        gemini_check(resp)
        return (resp.text or "").strip()

    resp = anthropic_client().beta.messages.create(
        model=model, max_tokens=max_tokens, system=system,
        messages=[{"role": "user", "content": prompt}],
        output_config={"effort": effort},
        betas=[FALLBACK_BETA], fallbacks="default",
    )
    if resp.stop_reason == "refusal":
        raise LLMRefusal("The model declined this request.")
    return "".join(b.text for b in resp.content if b.type == "text").strip()
