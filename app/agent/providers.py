"""Per-provider adapters for the agent loop.

Each adapter keeps history in its provider's native JSON form (so it can be stored in
Postgres and replayed unchanged, preserving Claude thinking blocks / Gemini thought
signatures) and exposes the same four operations to app/agent/agent.py.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from app import llm
from app.agent.tools import TOOLS


@dataclass
class ToolCall:
    id: str | None
    name: str
    args: dict


@dataclass
class Step:
    message: dict                      # assistant message to append to history
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    status: str = "done"               # done | tools | refusal | truncated | pause


class AnthropicAdapter:
    name = "anthropic"

    def user_message(self, texts: list[str]) -> dict:
        return {"role": "user", "content": [{"type": "text", "text": t} for t in texts]}

    def call(self, system: str, history: list[dict], effort: str) -> Step:
        resp = llm.anthropic_client().beta.messages.create(
            model=llm.default_model(),
            max_tokens=16000,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            tools=TOOLS,
            messages=history,
            output_config={"effort": effort},
            betas=[llm.FALLBACK_BETA],
            fallbacks="default",
        )
        msg = {"role": "assistant",
               "content": [b.model_dump(mode="json", by_alias=True, exclude_none=True) for b in resp.content]}
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        calls = [ToolCall(b.id, b.name, b.input) for b in resp.content if b.type == "tool_use"]
        status = {"refusal": "refusal", "max_tokens": "truncated", "pause_turn": "pause"}.get(resp.stop_reason)
        return Step(msg, text, calls, status or ("tools" if calls else "done"))

    def tool_results(self, results: list[tuple[ToolCall, str, bool]]) -> dict:
        return {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": c.id, "content": out, "is_error": err}
            for c, out, err in results
        ]}


class GeminiAdapter:
    name = "gemini"

    def __init__(self) -> None:
        from google.genai import types

        self.types = types
        decls = []
        for t in TOOLS:
            schema = {k: v for k, v in t["input_schema"].items() if k != "additionalProperties"}
            kwargs = {"parameters_json_schema": schema} if schema.get("properties") else {}
            decls.append(types.FunctionDeclaration(name=t["name"], description=t["description"], **kwargs))
        self.tools = [types.Tool(function_declarations=decls)]

    def user_message(self, texts: list[str]) -> dict:
        return {"role": "user", "parts": [{"text": t} for t in texts]}

    def call(self, system: str, history: list[dict], effort: str) -> Step:
        t = self.types
        resp = llm.gemini_call(
            model=llm.default_model(),
            contents=[t.Content.model_validate(c) for c in history],
            config=t.GenerateContentConfig(
                system_instruction=system,
                tools=self.tools,
                automatic_function_calling=t.AutomaticFunctionCallingConfig(disable=True),
                thinking_config=t.ThinkingConfig(thinking_level=llm.GEMINI_THINKING.get(effort, "medium")),
                max_output_tokens=16000,
            ),
        )
        try:
            llm.gemini_check(resp)
        except llm.LLMRefusal:
            return Step({"role": "model", "parts": [{"text": "(declined)"}]}, status="refusal")
        except RuntimeError:
            return Step({"role": "model", "parts": [{"text": "(cut off)"}]}, status="truncated")
        content = resp.candidates[0].content
        # Keep the whole content (incl. thought signatures) so the next call can replay it.
        msg = content.model_dump(mode="json", exclude_none=True)
        msg.setdefault("role", "model")
        text = "".join(p.text for p in (content.parts or []) if p.text and not p.thought).strip()
        calls = [ToolCall(fc.id, fc.name, dict(fc.args or {})) for fc in (resp.function_calls or [])]
        return Step(msg, text, calls, "tools" if calls else "done")

    def tool_results(self, results: list[tuple[ToolCall, str, bool]]) -> dict:
        parts = []
        for c, out, _err in results:
            part = self.types.Part.from_function_response(name=c.name, response=json.loads(out), id=c.id)
            parts.append(part.model_dump(mode="json", exclude_none=True))
        return {"role": "user", "parts": parts}


_ADAPTERS = {"anthropic": AnthropicAdapter, "gemini": GeminiAdapter}
_cache: dict = {}


def get_adapter():
    name = llm.provider()
    if name not in _cache:
        _cache[name] = _ADAPTERS[name]()
    return _cache[name]
