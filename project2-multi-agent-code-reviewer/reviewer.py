"""
Multi-Agent Code Reviewer
Demonstrates: Orchestrator pattern, specialist agents, parallel execution
"""

import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from shared_llm import build_openai_compat_client, chat_completion_text, get_chat_model

client = build_openai_compat_client()
MODEL = get_chat_model()

SAMPLE_CODE = '''
import sqlite3
import hashlib

def login(username, password):
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    # Get user from database
    query = f"SELECT * FROM users WHERE username = '{username}'"
    cursor.execute(query)
    user = cursor.fetchone()
    
    if user and user[2] == password:
        return {"status": "ok", "user_id": user[0]}
    return {"status": "fail"}

def process_payment(amount, card_number):
    # Process the payment
    print(f"Processing payment of {amount} with card {card_number}")
    # TODO: add actual payment processing
    return True

def get_all_users():
    conn = sqlite3.connect("users.db")  
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users")
    return cursor.fetchall()
'''


@dataclass
class ReviewResult:
    agent: str
    findings: list[str]
    severity: str  # "critical", "high", "medium", "low"
    raw_response: str


def call_specialist(system_prompt: str, code: str, agent_name: str) -> ReviewResult:
    """Call a single specialist agent and parse its structured response."""
    raw = chat_completion_text(
        client,
        MODEL,
        system=system_prompt,
        user=f"Review this code:\n\n```python\n{code}\n```\n\nRespond with valid JSON only.",
        max_tokens=1500,
    ).strip()

    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    try:
        parsed = json.loads(raw)
        return ReviewResult(
            agent=agent_name,
            findings=parsed.get("findings", []),
            severity=parsed.get("severity", "medium"),
            raw_response=raw,
        )
    except json.JSONDecodeError:
        return ReviewResult(
            agent=agent_name,
            findings=[f"Agent response (parse error): {raw[:300]}"],
            severity="medium",
            raw_response=raw,
        )


SECURITY_PROMPT = """You are a senior security engineer specialising in Python application security.
Identify security vulnerabilities including: SQL injection, hardcoded secrets, missing auth, 
insecure data handling, and OWASP Top 10 issues.

Respond ONLY with this JSON structure (no markdown, no extra text):
{
  "findings": ["finding 1", "finding 2"],
  "severity": "critical|high|medium|low"
}"""

STYLE_PROMPT = """You are a senior Python engineer focused on code quality.
Check for: PEP 8 violations, missing docstrings, poor naming, missing type hints,
missing error handling, resource leaks (unclosed connections), and anti-patterns.

Respond ONLY with this JSON structure (no markdown, no extra text):
{
  "findings": ["finding 1", "finding 2"],
  "severity": "critical|high|medium|low"
}"""

PERFORMANCE_PROMPT = """You are a backend performance engineer.
Identify: N+1 queries, missing connection pooling, inefficient algorithms,
missing indexes implied by query patterns, and unnecessary database round-trips.

Respond ONLY with this JSON structure (no markdown, no extra text):
{
  "findings": ["finding 1", "finding 2"],
  "severity": "critical|high|medium|low"
}"""


async def run_specialist_async(system_prompt: str, code: str, name: str) -> ReviewResult:
    """Run a specialist in a thread pool so we can parallelize."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None, call_specialist, system_prompt, code, name
    )


async def run_parallel_review(code: str) -> list[ReviewResult]:
    """Run all three specialists in parallel."""
    print("🔍 Running specialist agents in parallel...\n")
    tasks = [
        run_specialist_async(SECURITY_PROMPT, code, "Security Agent"),
        run_specialist_async(STYLE_PROMPT, code, "Style Agent"),
        run_specialist_async(PERFORMANCE_PROMPT, code, "Performance Agent"),
    ]
    return await asyncio.gather(*tasks)


def orchestrate(code: str, results: list[ReviewResult]) -> str:
    """Orchestrator synthesises all specialist findings into a final report."""
    print("🧠 Orchestrator synthesising findings...\n")

    findings_text = "\n\n".join(
        f"=== {r.agent} (severity: {r.severity}) ===\n" + "\n".join(f"- {f}" for f in r.findings)
        for r in results
    )

    return chat_completion_text(
        client,
        MODEL,
        system="""You are a senior engineering lead synthesising a multi-agent code review.
Your job is to:
1. Deduplicate overlapping findings
2. Prioritise by business risk (security > correctness > performance > style)
3. Write a clear, actionable report with a numbered priority list
4. Give an overall risk rating and a go/no-go recommendation""",
        user=(
            f"Original code:\n```python\n{code}\n```\n\nSpecialist findings:\n{findings_text}\n\n"
            f"Write the final review report."
        ),
        max_tokens=2000,
    )


def main(code: Optional[str] = None):
    code = code or SAMPLE_CODE
    print("=" * 60)
    print("MULTI-AGENT CODE REVIEWER")
    print("=" * 60)
    print(f"\nCode to review ({len(code.splitlines())} lines):\n")
    print(code)
    print("\n" + "=" * 60 + "\n")

    results = asyncio.run(run_parallel_review(code))

    for r in results:
        severity_icon = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🟢"}.get(r.severity, "⚪")
        print(f"{severity_icon} {r.agent}: {len(r.findings)} finding(s) [{r.severity}]")
        for f in r.findings:
            print(f"   • {f}")
        print()

    print("=" * 60)
    final_report = orchestrate(code, results)
    print("\n📋 FINAL REPORT\n")
    print(final_report)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        with open(sys.argv[1]) as f:
            main(f.read())
    else:
        main()
