# Agentic AI Portfolio

A showcase of **9 production-quality AI agent projects**, each using a different real-world framework. Every project demonstrates the framework's unique strengths — not toy examples, not simulations.

## Framework Map

| # | Project | Framework | Key Concepts |
|---|---|---|---|
| 1 | [ReAct Agent](./project1-react-agent/) | **LangChain** | `create_react_agent`, `AgentExecutor`, `@tool`, real Tavily search |
| 2 | [Multi-Agent Code Reviewer](./project2-multi-agent-code-reviewer/) | **CrewAI** | `Agent`, `Task`, `Crew`, `Process.sequential`, role-based specialists |
| 3 | [Persistent Memory Agent](./project3-persistent-memory-agent/) | **LlamaIndex** | `VectorStoreIndex`, `ChromaVectorStore`, real embeddings, `ChatMemoryBuffer` |
| 4 | [Agent Eval Framework](./project4-agent-eval-framework/) | **DeepEval** | `GEval` LLM-as-judge, `BaseMetric`, `evaluate()`, CI-ready |
| 5 | [Research Pipeline](./project5-research-pipeline/) | **LangGraph** | `StateGraph`, conditional edges, `MemorySaver`, real Tavily search per node |
| 6 | [Collaborative Coding Team](./project6-coding-team/) | **AutoGen** | `GroupChat`, `AssistantAgent`, `UserProxyAgent`, code execution |
| 7 | [Enterprise Process Assistant](./project7-enterprise-assistant/) | **Semantic Kernel** | `@kernel_function` plugins, `FunctionChoiceBehavior.Auto()`, `ChatHistory` |
| 8 | [Structured Data Extraction](./project8-structured-extraction/) | **Pydantic AI** | `result_type`, `@agent.tool`, `RunContext`, `ModelRetry`, field validators |
| 9 | [Observability & Tracing](./project9-observability/) | **Arize Phoenix** | OTEL auto-instrumentation, custom spans, token counting, latency histograms |

## Observability Strategy

Two complementary layers:

| Layer | Scope | Setup |
|---|---|---|
| **LangSmith** | P1 + P5 (LangChain / LangGraph) | Set `LANGCHAIN_TRACING_V2=true` + `LANGCHAIN_API_KEY` |
| **Arize Phoenix** | P2–P9 (all other frameworks) | Runs locally at `http://localhost:6006` — no account needed |

## Setup

```bash
# 1. Clone and enter the repo
git clone https://github.com/ernesthenry/agentic_ai_portfolio && cd agentic_ai_portfolio

# 2. Copy and fill in your API keys
cp .env.example .env
# Required: OPENROUTER_API_KEY or OPENAI_API_KEY
# Required for P1 + P5 web search: TAVILY_API_KEY
# Optional (LangSmith): LANGCHAIN_API_KEY

# 3. Install dependencies for any project
pip install -r project1-react-agent/requirements.txt

# 4. Run it
python project1-react-agent/agent.py
```

## API Keys Needed

| Key | Where to get | Used by |
|---|---|---|
| `OPENROUTER_API_KEY` or `OPENAI_API_KEY` | [openrouter.ai](https://openrouter.ai) / [platform.openai.com](https://platform.openai.com) | All projects |
| `TAVILY_API_KEY` | [tavily.com](https://tavily.com) — free tier | P1, P5 |
| `LANGCHAIN_API_KEY` | [smith.langchain.com](https://smith.langchain.com) — free | P1, P5 (optional tracing) |

## Project Descriptions

### P1 — ReAct Agent (LangChain)
`create_react_agent` + `AgentExecutor` with real Tavily web search, file I/O, and Python execution. LangSmith auto-traces every Thought/Action/Observation cycle.

### P2 — Multi-Agent Code Reviewer (CrewAI)
Three specialist agents (Security, Style, Performance) run sequentially then an Orchestrator agent synthesises a prioritised final report. Phoenix traces the CrewAI spans.

### P3 — Persistent Memory Agent (LlamaIndex)
Memories persist across sessions in a local ChromaDB vector store with real embeddings. The `OpenAIAgent` uses `save_memory` / `search_memory` tools and a `ChatMemoryBuffer` for short-term context.

### P4 — Agent Eval Framework (DeepEval)
`GEval` grades open-ended responses against a rubric (LLM-as-judge). `ContainsStringsMetric` handles deterministic checks. `evaluate()` outputs JSON reports and exits non-zero on CI regression.

### P5 — Research Pipeline (LangGraph)
A stateful `StateGraph`: Planner → Researcher (real Tavily) → Writer → Reviewer with a conditional edge that loops back to Writer if quality < 0.8 (max 2 revisions). `MemorySaver` enables human-in-the-loop checkpointing.

### P6 — Collaborative Coding Team (AutoGen)
Three agents in a `GroupChat`: Coder writes, CodeReviewer critiques, Executor runs the code. Terminates when the Coder signals `TASK_COMPLETE`.

### P7 — Enterprise Process Assistant (Semantic Kernel)
Four `@kernel_function` plugins: Email, Document, Scheduler, Data. `FunctionChoiceBehavior.Auto()` automatically selects the right plugin(s) for each user request. Full multi-turn `ChatHistory`.

### P8 — Structured Data Extraction (Pydantic AI)
Extracts fully-typed `InvoiceData` (with `LineItem` list, field validators, currency normalisation) from raw invoice text. `result_type` guarantees structured output; `ModelRetry` auto-re-prompts on validation failure.

### P9 — Observability & Tracing (Arize Phoenix)
Launches a local Phoenix UI, instruments all OpenAI calls via OTEL, wraps agent runs and tool calls in custom spans, and exposes a `analyze_traces.py` script that queries the span DataFrame for cost/latency reports.
