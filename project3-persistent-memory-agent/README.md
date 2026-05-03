# Persistent Memory Agent

A conversational AI agent that remembers facts across sessions using a vector store. Quit and restart — it still knows your name, preferences, and what you've discussed before.

## What it demonstrates

- **Cross-session persistence** — memories survive process restarts via `memory_store.json`
- **Vector similarity search** — finds relevant memories using cosine similarity (swap for Pinecone/pgvector in prod)
- **Memory distillation** — compresses old memories to keep context windows manageable
- **Tool-driven memory management** — agent decides what to remember via `save_memory` / `search_memory` tools

## Architecture

```
User message
     │
     ▼
search_memory ──▶ MemoryStore (cosine similarity) ──▶ Relevant context
     │
     ▼
LLM responds with context-aware reply
     │
     ▼
save_memory ──▶ MemoryStore ──▶ memory_store.json (persisted to disk)
```

## Setup

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY=your_key_here   # or OPENAI_API_KEY
export LLM_MODEL=gpt-4o-mini
python memory_agent.py
```

## Example session

```
# Session 1
You: My name is David and I'm building an agentic AI portfolio for Big Tech interviews
Assistant: Great to meet you, David! I'll remember that...

# Kill the process. Restart.

# Session 2  
You: What was I working on?
Assistant: You mentioned you're building an agentic AI portfolio targeting Big Tech interviews, David.
```

## Production upgrade path

| Component | Dev version | Production version |
|---|---|---|
| Embeddings | Character frequency vector | `voyage-3` or `text-embedding-3-small` |
| Vector store | JSON file + cosine loop | Pinecone, Weaviate, or pgvector |
| Memory distillation | On-demand command | Scheduled background job |
| Persistence | Local file | S3 or managed DB |

## Key concepts shown

| Concept | Where |
|---|---|
| Vector similarity search | `MemoryStore.search()` |
| Embedding generation | `MemoryStore.embed()` — swap stub for real API |
| Memory distillation | `MemoryStore.distill()` |
| Tool-driven memory | `save_memory` / `search_memory` tool definitions |
| Agentic tool loop | `continue_conversation_with_tools()` until no tool calls |
