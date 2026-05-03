"""
Persistent Memory Agent
Demonstrates: Cross-session memory, vector similarity search, memory distillation
"""

import json
import math
import sys
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from shared_llm import (  # noqa: E402
    build_openai_compat_client,
    chat_completion_text,
    continue_conversation_with_tools,
    get_chat_model,
)

client = build_openai_compat_client()
MODEL = get_chat_model()
MEMORY_FILE = Path("memory_store.json")


@dataclass
class Memory:
    id: str
    content: str
    embedding: list[float]
    created_at: str
    access_count: int = 0
    last_accessed: Optional[str] = None
    tags: Optional[list[str]] = None

    def __post_init__(self):
        if self.tags is None:
            self.tags = []


class MemoryStore:
    """
    Simple persistent vector store using cosine similarity.
    In production: swap for Pinecone, Weaviate, or pgvector.
    """

    def __init__(self, path: Path = MEMORY_FILE):
        self.path = path
        self.memories: list[Memory] = []
        self.load()

    def load(self):
        if self.path.exists():
            data = json.loads(self.path.read_text())
            self.memories = [Memory(**m) for m in data]
            print(f"📂 Loaded {len(self.memories)} memories from disk.")
        else:
            print("📂 Fresh memory store — no prior sessions.")

    def save(self):
        self.path.write_text(json.dumps([asdict(m) for m in self.memories], indent=2))

    def embed(self, text: str) -> list[float]:
        """
        Lightweight stand-in embedding (no API key). Swap for real embeddings in prod.
        """
        vec = [0.0] * 128
        for ch in text.lower():
            vec[ord(ch) % 128] += 1.0
        for i in range(len(text) - 1):
            idx = (ord(text[i]) * 31 + ord(text[i + 1])) % 128
            vec[idx] += 0.5
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def cosine_similarity(self, a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    def add(self, content: str, tags: list[str] = None) -> Memory:
        memory = Memory(
            id=str(uuid.uuid4())[:8],
            content=content,
            embedding=self.embed(content),
            created_at=datetime.now().isoformat(),
            tags=tags or [],
        )
        self.memories.append(memory)
        self.save()
        return memory

    def search(self, query: str, top_k: int = 5, min_score: float = 0.3) -> list[tuple[Memory, float]]:
        if not self.memories:
            return []
        q_emb = self.embed(query)
        scored = [
            (m, self.cosine_similarity(q_emb, m.embedding))
            for m in self.memories
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        results = [(m, s) for m, s in scored if s >= min_score][:top_k]
        for m, _ in results:
            m.access_count += 1
            m.last_accessed = datetime.now().isoformat()
        if results:
            self.save()
        return results

    def distill(self):
        if len(self.memories) < 10:
            print("Not enough memories to distill yet.")
            return

        old = [m for m in self.memories if m.access_count == 0]
        if len(old) < 5:
            print("Not enough un-accessed memories to distill.")
            return

        print(f"🔄 Distilling {len(old)} old memories...")
        combined = "\n".join(f"- {m.content}" for m in old)

        summary = chat_completion_text(
            client,
            MODEL,
            user=(
                "Summarise these memories into 3-5 concise bullet points, preserving all unique facts:\n\n"
                f"{combined}"
            ),
            max_tokens=500,
        )

        for m in old:
            self.memories.remove(m)
        self.add(f"[Distilled summary] {summary}", tags=["distilled"])
        print(f"✅ Distilled {len(old)} memories → 1 summary")


store = MemoryStore()

TOOLS = [
    {
        "name": "save_memory",
        "description": "Save an important fact or piece of information to long-term memory.",
        "input_schema": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "The information to remember"},
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional tags",
                },
            },
            "required": ["content"],
        },
    },
    {
        "name": "search_memory",
        "description": "Search long-term memory for relevant information.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to search for"},
                "top_k": {"type": "integer", "description": "How many results to return", "default": 3},
            },
            "required": ["query"],
        },
    },
    {
        "name": "list_memories",
        "description": "List all stored memories (useful for auditing what the agent knows).",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
]


def execute_tool(name: str, inp: dict) -> str:
    if name == "save_memory":
        m = store.add(inp["content"], inp.get("tags", []))
        return f"Saved memory [{m.id}]: {inp['content']}"

    elif name == "search_memory":
        results = store.search(inp["query"], top_k=inp.get("top_k", 3))
        if not results:
            return "No relevant memories found."
        return "\n".join(
            f"[{m.id}] (score: {s:.2f}) {m.content}"
            for m, s in results
        )

    elif name == "list_memories":
        if not store.memories:
            return "Memory is empty."
        return "\n".join(
            f"[{m.id}] [{','.join(m.tags) or 'no tags'}] {m.content[:100]}"
            for m in store.memories
        )

    return f"Unknown tool: {name}"


def chat(user_message: str, history: list) -> tuple[str, list]:
    """Single turn of the memory-augmented conversation."""
    history.append({"role": "user", "content": user_message})

    system = """You are a personal assistant with persistent long-term memory.

At the START of every response:
1. Use search_memory to check if you know anything relevant to the user's message
2. Use save_memory to store any new important facts the user shares (preferences, names, projects, goals)

Be conversational and reference what you remember naturally."""

    reply = continue_conversation_with_tools(
        client,
        MODEL,
        system=system,
        history=history,
        tools_anthropic_style=TOOLS,
        execute_tool=execute_tool,
        max_tokens=2000,
    )
    return reply, history


def main():
    print("=" * 60)
    print("PERSISTENT MEMORY AGENT")
    print("=" * 60)
    print("Memories persist across sessions (memory_store.json)")
    print("Commands: 'distill' to compress old memories, 'quit' to exit\n")

    history = []
    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            break
        if user_input.lower() == "distill":
            store.distill()
            continue

        reply, history = chat(user_input, history)
        print(f"\nAssistant: {reply}\n")


if __name__ == "__main__":
    main()
