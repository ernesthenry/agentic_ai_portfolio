"""
Collaborative Coding Team — AutoGen
Demonstrates: ConversableAgent, AssistantAgent, UserProxyAgent,
              GroupChat, GroupChatManager, code execution, termination conditions
Framework: pyautogen >= 0.2.38
Observability: Arize Phoenix via OTEL (uncomment block below)
"""

import os
import sys
from pathlib import Path

import autogen
from autogen import AssistantAgent, GroupChat, GroupChatManager, UserProxyAgent

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


# ─── Optional: Arize Phoenix observability ────────────────────────────────────
# import phoenix as px
# from openinference.instrumentation.openai import OpenAIInstrumentor
# session = px.launch_app()
# OpenAIInstrumentor().instrument()


# ─── LLM config (OpenRouter or OpenAI) ───────────────────────────────────────

def build_config_list() -> list[dict]:
    router_key = os.environ.get("OPENROUTER_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")
    model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    if router_key:
        return [{
            "model": model,
            "api_key": router_key,
            "base_url": "https://openrouter.ai/api/v1",
            "api_type": "openai",
        }]
    if openai_key:
        return [{"model": model, "api_key": openai_key}]
    raise RuntimeError("Set OPENROUTER_API_KEY or OPENAI_API_KEY.")


config_list = build_config_list()
llm_config = {
    "config_list": config_list,
    "timeout": 120,
    "cache_seed": None,   # disable caching for live demos
}

# Work directory for code execution
WORK_DIR = Path("coding_workspace")
WORK_DIR.mkdir(exist_ok=True)


# ─── Agent definitions ────────────────────────────────────────────────────────

coder = AssistantAgent(
    name="Coder",
    system_message=(
        "You are an expert Python developer. Write clean, well-commented, production-quality code. "
        "Always include type hints and docstrings. When writing code, wrap it in a Python code block. "
        "After writing code, say 'Please review and execute this code.' "
        "If the Executor reports an error, fix it immediately. "
        "Once the task is complete and code runs successfully, say 'TASK_COMPLETE'."
    ),
    llm_config=llm_config,
)

code_reviewer = AssistantAgent(
    name="CodeReviewer",
    system_message=(
        "You are a senior software engineer performing code reviews. "
        "Review code for: correctness, edge cases, error handling, efficiency, and style. "
        "Be specific — point to exact lines. If code is acceptable, say 'LGTM — please execute.' "
        "If code needs changes, describe them precisely and ask the Coder to fix them. "
        "Never write or execute code yourself."
    ),
    llm_config=llm_config,
)

executor = UserProxyAgent(
    name="Executor",
    human_input_mode="NEVER",                   # fully automated
    max_consecutive_auto_reply=5,
    is_termination_msg=lambda x: "TASK_COMPLETE" in (x.get("content") or ""),
    code_execution_config={
        "work_dir": str(WORK_DIR),
        "use_docker": False,                    # set True in production for sandboxing
        "timeout": 30,
    },
    system_message=(
        "You execute Python code blocks provided by the Coder. "
        "Report the exact stdout/stderr output. Do not modify the code."
    ),
)


# ─── GroupChat ────────────────────────────────────────────────────────────────

def run_coding_team(task: str) -> None:
    """Launch the three-agent coding team on a given programming task."""
    print("=" * 60)
    print("COLLABORATIVE CODING TEAM — AutoGen")
    print("=" * 60)
    print(f"\nTask: {task}\n")

    groupchat = GroupChat(
        agents=[coder, code_reviewer, executor],
        messages=[],
        max_round=18,
        speaker_selection_method="round_robin",  # Coder → Reviewer → Executor → repeat
    )

    manager = GroupChatManager(
        groupchat=groupchat,
        llm_config=llm_config,
    )

    # Kick off the group chat with the task
    executor.initiate_chat(
        manager,
        message=(
            f"Task for the team:\n\n{task}\n\n"
            "Coder: please write the solution. "
            "CodeReviewer: review the code. "
            "Executor: run the final approved code."
        ),
    )

    print("\n" + "=" * 60)
    print(f"💾 Any generated files are in: {WORK_DIR.resolve()}")
    print("=" * 60)


# ─── Entry point ──────────────────────────────────────────────────────────────

TASKS = [
    (
        "Write a Python function that implements a binary search algorithm with full type hints, "
        "docstring, and at least 5 unit tests using unittest. Run the tests to confirm they all pass."
    ),
    (
        "Write a Python class `RateLimiter` that limits a function to N calls per second "
        "using a token bucket algorithm. Include a demonstration that shows it working."
    ),
]

if __name__ == "__main__":
    task = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else TASKS[0]
    run_coding_team(task)
