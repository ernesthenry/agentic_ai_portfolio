# ReAct Agent — Built from Scratch

A production-quality ReAct (Reason + Act) agent implemented with the OpenAI-compatible chat API (OpenRouter or OpenAI) — no LangChain, no abstractions.

## What it demonstrates

- **Tool use loop**: The full think → act → observe cycle, manually implemented
- **Multiple tools**: File I/O, Python execution, web search, datetime
- **Clean architecture**: Separation between the agent loop and tool execution
- **Error handling**: Every tool call wrapped with graceful failure

## Why this matters to employers

Most candidates use frameworks and can't explain what happens underneath. This project shows you understand the primitives: how tool calls map to API messages, how history is constructed, and when the model stops versus keeps calling tools.

## Setup

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY=your_key_here   # or OPENAI_API_KEY
export LLM_MODEL=gpt-4o-mini              # on OpenRouter try: openai/gpt-4o-mini
python agent.py
```

## Project structure

```
agentic_ai_portfolio/
├── shared_llm.py     # OpenRouter / OpenAI client + tool helpers
project1-react-agent/
├── agent.py          # Core ReAct loop + tool definitions + tool executor
└── requirements.txt
```

## Extending this

- Swap `web_search` stub for real Tavily or SerpAPI integration
- Add a `bash` tool for shell commands
- Add streaming output via `client.messages.stream()`
- Wrap in FastAPI for a REST endpoint

## Key concepts shown

| Concept | Where in code |
|---|---|
| Tool schema definition | `TOOLS` list at top of file |
| Tool execution dispatch | `execute_tool()` function |
| ReAct loop | `run_agent()` while loop |
| Stop condition detection | No `tool_calls` on assistant message / `finish_reason` stop |
| Message history management | `messages` list, appended each iteration |
