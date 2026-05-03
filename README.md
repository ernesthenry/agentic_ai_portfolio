# Agentic AI Portfolio

Four production-quality Python projects demonstrating agentic AI engineering—tool loops, multi-agent systems, memory, and evaluation—using an **OpenAI-compatible API** (OpenRouter or OpenAI direct; no LangChain).

**Author:** [Kato Ernest Henry](https://github.com/ernesthenry) · **Companion repo:** [Data Science Portfolio](https://github.com/ernesthenry/data-science-portfolio) (ML, RAG demos, MLOps, churn, fraud, recsys).

## Projects

| # | Project | Key concepts |
|---|---|---|
| 1 | [ReAct Agent from Scratch](./project1-react-agent/) | Tool use, think-act-observe loop, no frameworks |
| 2 | [Multi-Agent Code Reviewer](./project2-multi-agent-code-reviewer/) | Orchestrator pattern, parallel agents, structured outputs |
| 3 | [Persistent Memory Agent](./project3-persistent-memory-agent/) | Vector search, cross-session memory, distillation |
| 4 | [Agent Eval Framework](./project4-agent-eval-framework/) | LLM-as-judge, benchmarking, CI integration |

## Quick start

```bash
# Set your API key (OpenRouter is checked first, then OpenAI)
export OPENROUTER_API_KEY=your_key_here
# or: export OPENAI_API_KEY=your_key_here

# Optional: model id (OpenRouter often uses prefixes, e.g. openai/gpt-4o-mini)
export LLM_MODEL=gpt-4o-mini

# Run one project at a time (from repo root — scripts load ../shared_llm.py)
cd project1-react-agent && pip install -r requirements.txt && python agent.py

cd ../project2-multi-agent-code-reviewer && pip install -r requirements.txt && python reviewer.py

cd ../project3-persistent-memory-agent && pip install -r requirements.txt && python memory_agent.py

cd ../project4-agent-eval-framework && pip install -r requirements.txt && python eval_framework.py
```

## What each project shows employers

**Project 1** — You understand the primitives. You can explain how tool use works at the API level (chat completions + function calling), not just "I used a framework."

**Project 2** — You think in systems. Orchestrator + specialist agents is the dominant pattern in production AI engineering today.

**Project 3** — You understand memory and context management — critical for any long-running agent in production.

**Project 4** — You measure what you build. Most candidates can't answer "how do you know your agent is getting better?" This project answers that.

## Stack

- Python 3.11+
- `openai` Python SDK in [OpenAI-compatible mode](https://openrouter.ai/docs) (OpenRouter or OpenAI)
- Shared helpers in `shared_llm.py` at repo root; each project adds the parent directory to `sys.path` when you run its script from that folder

## Links

- [Data Science Portfolio](https://github.com/ernesthenry/data-science-portfolio) — classical ML, forecasting, experimentation, RAG retrieval demos, MLOps
- [GitHub profile](https://github.com/ernesthenry)
