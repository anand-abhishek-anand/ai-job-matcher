"""Gemini adapter for the agent loop.

History is kept in Gemini's native Content JSON so it can be stored in Postgres and replayed
unchanged; this preserves the thought signatures Gemini needs across tool-calling turns.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache

from app import llm
from app.agent.tools import TOOLS


@dataclass
class ToolCall:
    id: str | None
    name: str
    args: dict


@dataclass
class Step:
    message: dict                      # model message to append to history
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    status: str = "done"               # done | tools | refusal | truncated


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


@lru_cache
def get_adapter() -> GeminiAdapter:
    return GeminiAdapter()
