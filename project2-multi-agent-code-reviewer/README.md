# Multi-Agent Code Reviewer

Three specialist AI agents run in parallel to review code, then an orchestrator synthesises a final report. Pass it any Python file.

## What it demonstrates

- **Orchestrator + specialist pattern** — the dominant architecture in production agentic systems
- **Parallel agent execution** — specialists run concurrently via `asyncio`, cutting latency by ~3×
- **Structured outputs** — each specialist returns strict JSON; the orchestrator gets clean data
- **Separation of concerns** — security, style, and performance agents each have focused system prompts

## Architecture

```
          ┌─── Security Agent ───┐
Code ──▶ Dispatcher             ├──▶ Orchestrator ──▶ Final Report
          ├─── Style Agent ──────┤
          └─── Perf Agent ───────┘
             (run in parallel)
```

## Setup

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY=your_key_here   # or OPENAI_API_KEY
export LLM_MODEL=gpt-4o-mini

# Review sample code (built-in)
python reviewer.py

# Review your own file
python reviewer.py path/to/your_code.py
```

## Example output

```
🔴 Security Agent: 3 finding(s) [critical]
   • SQL injection vulnerability in login() — username parameter interpolated directly
   • Plaintext password comparison — passwords stored and compared without hashing
   • No authentication on get_all_users() — exposes all user data

🟡 Style Agent: 4 finding(s) [medium]
   • Missing docstrings on all three functions
   • Database connections never closed — resource leak
   • No type hints
   • TODO comment in production code path

🟠 Performance Agent: 2 finding(s) [high]
   • No connection pooling — new sqlite3.connect() on every call
   • get_all_users() fetches entire table with no pagination

📋 FINAL REPORT
[Synthesised priority list from orchestrator...]
```

## Key concepts shown

| Concept | Where |
|---|---|
| Parallel agent execution | `run_parallel_review()` with `asyncio.gather()` |
| Structured JSON output | Each specialist prompt + `ReviewResult` dataclass |
| Orchestrator synthesis | `orchestrate()` function |
| Clean data flow | `ReviewResult` dataclass between agents |
