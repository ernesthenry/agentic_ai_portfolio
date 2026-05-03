"""
ReAct Agent - Built from scratch using an OpenAI-compatible API (OpenAI or OpenRouter).
Demonstrates: Tool use, think-act-observe loop, no agent frameworks.
"""

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

# Repo-root helper so `python agent.py` from this folder still finds shared_llm.
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from shared_llm import (  # noqa: E402
    anthropic_style_tools_to_openai,
    build_openai_compat_client,
    get_chat_model,
)

client = build_openai_compat_client()
MODEL = get_chat_model()

TOOLS = [
    {
        "name": "web_search",
        "description": "Search the web for current information on a topic.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query"}
            },
            "required": ["query"],
        },
    },
    {
        "name": "read_file",
        "description": "Read the contents of a local file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path to read"}
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write content to a local file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path to write"},
                "content": {"type": "string", "description": "Content to write"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "run_python",
        "description": "Execute a Python code snippet and return output.",
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python code to execute"}
            },
            "required": ["code"],
        },
    },
    {
        "name": "get_datetime",
        "description": "Get the current date and time.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
]

TOOLS_OPENAI = anthropic_style_tools_to_openai(TOOLS)


def execute_tool(tool_name: str, tool_input: dict) -> str:
    """Execute a tool and return its result as a string."""
    print(f"  ⚙  Tool: {tool_name}({json.dumps(tool_input, indent=2)})")

    if tool_name == "web_search":
        query = tool_input["query"]
        return (
            f"[Simulated search results for '{query}']\n1. Example result about {query}\n"
            f"2. Another relevant result\nNote: Replace with real search API in production."
        )

    elif tool_name == "read_file":
        try:
            with open(tool_input["path"], "r") as f:
                return f.read()
        except FileNotFoundError:
            return f"Error: File '{tool_input['path']}' not found."
        except Exception as e:
            return f"Error reading file: {e}"

    elif tool_name == "write_file":
        try:
            parent = os.path.dirname(tool_input["path"])
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(tool_input["path"], "w") as f:
                f.write(tool_input["content"])
            return f"Successfully wrote {len(tool_input['content'])} characters to '{tool_input['path']}'."
        except Exception as e:
            return f"Error writing file: {e}"

    elif tool_name == "run_python":
        try:
            result = subprocess.run(
                ["python3", "-c", tool_input["code"]],
                capture_output=True,
                text=True,
                timeout=10,
            )
            output = result.stdout or result.stderr or "(no output)"
            return f"Output:\n{output}"
        except subprocess.TimeoutExpired:
            return "Error: Code execution timed out (10s limit)."
        except Exception as e:
            return f"Error executing code: {e}"

    elif tool_name == "get_datetime":
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    else:
        return f"Unknown tool: {tool_name}"


def run_agent(task: str, max_iterations: int = 10) -> str:
    """
    Core ReAct loop: Reason → Act → Observe, repeat until done.
    """
    print(f"\n{'='*60}")
    print(f"TASK: {task}")
    print(f"{'='*60}\n")

    messages = [{"role": "user", "content": task}]
    iteration = 0

    while iteration < max_iterations:
        iteration += 1
        print(f"--- Iteration {iteration} ---")

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS_OPENAI,
            tool_choice="auto",
            max_tokens=4096,
        )
        am = response.choices[0].message

        if am.content:
            snippet = am.content[:200] + ("..." if len(am.content) > 200 else "")
            print(f"  💭 Thought: {snippet}")

        messages.append(am.model_dump(exclude_none=True))

        if not am.tool_calls:
            final_text = (am.content or "").strip() or "Task complete."
            print(f"\n✅ Done after {iteration} iteration(s)")
            return final_text

        for tc in am.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            result = execute_tool(tc.function.name, args)
            print(f"  📤 Result: {result[:150]}{'...' if len(result) > 150 else ''}\n")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                }
            )

    return "Max iterations reached. Task may be incomplete."


if __name__ == "__main__":
    tasks = [
        "What is today's date? Then write a Python script that prints 'Hello from my ReAct agent!' and run it.",
        "Calculate the first 10 Fibonacci numbers using Python, then save the results to fibonacci.txt",
    ]

    for task in tasks:
        result = run_agent(task)
        print(f"\n📋 FINAL ANSWER:\n{result}\n")
        print("=" * 60 + "\n")
