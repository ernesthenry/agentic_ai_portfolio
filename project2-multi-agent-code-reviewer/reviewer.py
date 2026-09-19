"""
Multi-Agent Code Reviewer — CrewAI
Demonstrates: Agent, Task, Crew, Process.parallel, role-based orchestration
Framework: CrewAI >= 0.80
Observability: Arize Phoenix captures CrewAI spans via openinference-instrumentation-crewai
"""

import os
import sys
from pathlib import Path
from typing import Optional

from crewai import Agent, Crew, LLM, Process, Task

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


# ─── Optional: Arize Phoenix observability ────────────────────────────────────
# Uncomment to enable local trace UI at http://localhost:6006
# import phoenix as px
# from openinference.instrumentation.crewai import CrewAIInstrumentor
# session = px.launch_app()
# CrewAIInstrumentor().instrument()

# Disable CrewAI's own telemetry (it phones home by default)
os.environ.setdefault("CREWAI_TELEMETRY_OPT_OUT", "true")


# ─── LLM setup (OpenRouter or OpenAI) ─────────────────────────────────────────

def build_llm() -> LLM:
    router_key = os.environ.get("OPENROUTER_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")
    model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    if router_key:
        return LLM(
            model=f"openai/{model}",
            base_url="https://openrouter.ai/api/v1",
            api_key=router_key,
        )
    if openai_key:
        return LLM(model=model, api_key=openai_key)
    raise RuntimeError("Set OPENROUTER_API_KEY or OPENAI_API_KEY.")


llm = build_llm()

# ─── Sample code to review ────────────────────────────────────────────────────

SAMPLE_CODE = '''
import sqlite3
import hashlib

def login(username, password):
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    query = f"SELECT * FROM users WHERE username = \'{username}\'"
    cursor.execute(query)
    user = cursor.fetchone()
    if user and user[2] == password:
        return {"status": "ok", "user_id": user[0]}
    return {"status": "fail"}

def process_payment(amount, card_number):
    print(f"Processing payment of {amount} with card {card_number}")
    # TODO: add actual payment processing
    return True

def get_all_users():
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users")
    return cursor.fetchall()
'''


# ─── Specialist Agents ────────────────────────────────────────────────────────

security_agent = Agent(
    role="Senior Security Engineer",
    goal="Identify every security vulnerability in the provided Python code.",
    backstory=(
        "You are a senior application security engineer with 10+ years specialising "
        "in Python security. You know the OWASP Top 10 inside out and immediately spot "
        "SQL injection, hardcoded secrets, missing authentication, insecure data handling, "
        "and other common vulnerabilities. You are thorough and never miss a critical issue."
    ),
    llm=llm,
    verbose=True,
)

style_agent = Agent(
    role="Senior Python Engineer (Code Quality)",
    goal="Identify all code quality, style, and maintainability issues in the Python code.",
    backstory=(
        "You are a principal Python engineer who cares deeply about clean, maintainable code. "
        "You enforce PEP 8, require docstrings and type hints, catch anti-patterns, "
        "resource leaks (unclosed connections, files), poor naming, and missing error handling. "
        "You produce actionable, specific feedback — not vague suggestions."
    ),
    llm=llm,
    verbose=True,
)

performance_agent = Agent(
    role="Backend Performance Engineer",
    goal="Identify all performance and scalability issues in the Python code.",
    backstory=(
        "You are a backend engineer who has optimised Python services handling millions of "
        "requests per day. You spot N+1 queries, missing connection pooling, inefficient "
        "algorithms, unnecessary DB round-trips, missing indexes implied by query patterns, "
        "and other scalability bottlenecks at a glance."
    ),
    llm=llm,
    verbose=True,
)

orchestrator_agent = Agent(
    role="Engineering Lead (Code Review Synthesiser)",
    goal=(
        "Synthesise findings from multiple specialist agents into a clear, prioritised, "
        "actionable final code review report."
    ),
    backstory=(
        "You are a senior engineering lead who receives input from security, quality, and "
        "performance reviewers. You deduplicate overlapping findings, rank by business risk "
        "(security > correctness > performance > style), and produce a numbered priority list "
        "with an overall risk rating and a concrete go/no-go recommendation."
    ),
    llm=llm,
    verbose=True,
)


# ─── Tasks ────────────────────────────────────────────────────────────────────

def build_tasks(code: str) -> tuple[Task, Task, Task, Task]:
    code_block = f"```python\n{code}\n```"

    security_task = Task(
        description=f"Perform a thorough security audit of this Python code:\n\n{code_block}",
        expected_output=(
            "A bulleted list of security vulnerabilities found, each with: "
            "vulnerability name, affected function, description, and severity (critical/high/medium/low)."
        ),
        agent=security_agent,
    )

    style_task = Task(
        description=f"Perform a thorough code quality review of this Python code:\n\n{code_block}",
        expected_output=(
            "A bulleted list of code quality issues found, each with: "
            "issue type, affected location, description, and severity (high/medium/low)."
        ),
        agent=style_agent,
    )

    performance_task = Task(
        description=f"Perform a thorough performance and scalability review of this Python code:\n\n{code_block}",
        expected_output=(
            "A bulleted list of performance issues found, each with: "
            "issue type, affected location, description, and impact (high/medium/low)."
        ),
        agent=performance_agent,
    )

    synthesis_task = Task(
        description=(
            "Using the findings from the security, style, and performance agents, "
            "produce a final synthesised code review report."
        ),
        expected_output=(
            "A numbered priority list of all unique findings ranked by business risk, "
            "with an overall risk rating (Critical/High/Medium/Low) and "
            "a clear GO / NO-GO recommendation with justification."
        ),
        agent=orchestrator_agent,
        context=[security_task, style_task, performance_task],
    )

    return security_task, style_task, performance_task, synthesis_task


# ─── Runner ───────────────────────────────────────────────────────────────────

def review(code: Optional[str] = None) -> str:
    code = code or SAMPLE_CODE

    print("=" * 60)
    print("MULTI-AGENT CODE REVIEWER — CrewAI")
    print("=" * 60)
    print(f"\nCode to review ({len(code.splitlines())} lines):\n")
    print(code)
    print("\n" + "=" * 60 + "\n")

    security_task, style_task, performance_task, synthesis_task = build_tasks(code)

    crew = Crew(
        agents=[security_agent, style_agent, performance_agent, orchestrator_agent],
        tasks=[security_task, style_task, performance_task, synthesis_task],
        process=Process.sequential,  # specialists run first, then orchestrator synthesises
        verbose=True,
    )

    result = crew.kickoff()
    print("\n" + "=" * 60)
    print(" FINAL REPORT\n")
    print(result.raw)
    return result.raw


if __name__ == "__main__":
    if len(sys.argv) > 1:
        with open(sys.argv[1]) as f:
            review(f.read())
    else:
        review()
