"""
OpenAI-compatible chat: OpenRouter (OPENROUTER_API_KEY) or OpenAI (OPENAI_API_KEY).
Set LLM_MODEL to your provider's id (e.g. gpt-4o-mini or openai/gpt-4o-mini on OpenRouter).
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable

from openai import OpenAI

ToolFn = Callable[[str, dict[str, Any]], str]


def get_chat_model() -> str:
    return os.environ.get("LLM_MODEL", "gpt-4o-mini")


def build_openai_compat_client() -> OpenAI:
    router_key = os.environ.get("OPENROUTER_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")
    if router_key:
        return OpenAI(
            api_key=router_key,
            base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            default_headers={
                "HTTP-Referer": os.environ.get("OPENROUTER_HTTP_REFERER", "https://localhost"),
                "X-Title": os.environ.get("OPENROUTER_APP_NAME", "agentic-ai-portfolio"),
            },
        )
    if openai_key:
        return OpenAI(api_key=openai_key)
    raise RuntimeError(
        "Set OPENROUTER_API_KEY (OpenRouter) or OPENAI_API_KEY (OpenAI). "
        "Optional: LLM_MODEL (default gpt-4o-mini; on OpenRouter use e.g. openai/gpt-4o-mini)."
    )


def anthropic_style_tools_to_openai(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t["input_schema"],
            },
        }
        for t in tools
    ]


def chat_completion_text(
    client: OpenAI,
    model: str,
    *,
    system: str | None = None,
    user: str,
    max_tokens: int = 4096,
) -> str:
    messages: list[dict[str, Any]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
    )
    return (resp.choices[0].message.content or "").strip()


def run_agent_tool_loop(
    client: OpenAI,
    model: str,
    *,
    system: str | None,
    user_message: str,
    tools_anthropic_style: list[dict[str, Any]],
    execute_tool: ToolFn,
    max_iterations: int = 10,
    max_tokens: int = 4096,
) -> str:
    """Single-task ReAct-style loop: user message in, final assistant text out."""
    tools_oai = anthropic_style_tools_to_openai(tools_anthropic_style)
    messages: list[dict[str, Any]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user_message})

    for _ in range(max_iterations):
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools_oai,
            tool_choice="auto",
            max_tokens=max_tokens,
        )
        am = resp.choices[0].message
        messages.append(am.model_dump(exclude_none=True))

        if am.tool_calls:
            for tc in am.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = execute_tool(tc.function.name, args)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    }
                )
            continue

        return (am.content or "").strip()

    return "Max iterations reached. Task may be incomplete."


def continue_conversation_with_tools(
    client: OpenAI,
    model: str,
    *,
    system: str | None,
    history: list[dict[str, Any]],
    tools_anthropic_style: list[dict[str, Any]],
    execute_tool: ToolFn,
    max_tokens: int = 2000,
    max_inner_rounds: int = 24,
) -> str:
    """
    Extend `history` (user/assistant/tool only — no system stored in history).
    Prepend `system` on each API call. Returns final assistant text for this turn.
    """
    tools_oai = anthropic_style_tools_to_openai(tools_anthropic_style)

    for _ in range(max_inner_rounds):
        api_messages: list[dict[str, Any]] = []
        if system:
            api_messages.append({"role": "system", "content": system})
        api_messages.extend(history)

        resp = client.chat.completions.create(
            model=model,
            messages=api_messages,
            tools=tools_oai,
            tool_choice="auto",
            max_tokens=max_tokens,
        )
        am = resp.choices[0].message
        history.append(am.model_dump(exclude_none=True))

        if am.tool_calls:
            for tc in am.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = execute_tool(tc.function.name, args)
                history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    }
                )
            continue

        return (am.content or "").strip()

    return ""
