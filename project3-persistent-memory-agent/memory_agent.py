"""
Persistent Memory Agent — LlamaIndex
Demonstrates: VectorStoreIndex, ChromaVectorStore, OpenAIEmbedding,
              ChatMemoryBuffer, OpenAIAgent, real semantic memory retrieval
Framework: LlamaIndex >= 0.10
Observability: Arize Phoenix via openinference-instrumentation-llama-index
"""

import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import chromadb
from llama_index.agent.openai import OpenAIAgent
from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.schema import TextNode
from llama_index.core.tools import FunctionTool
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI as LlamaOpenAI
from llama_index.vector_stores.chroma import ChromaVectorStore

try:
    from llama_index.embeddings.fastembed import FastEmbedEmbedding
except ImportError:
    FastEmbedEmbedding = None  # type: ignore

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


# ─── Optional: Arize Phoenix observability ────────────────────────────────────
# import phoenix as px
# from openinference.instrumentation.llama_index import LlamaIndexInstrumentor
# session = px.launch_app()
# LlamaIndexInstrumentor().instrument()

CHROMA_DIR = "./chroma_memory_db"


# ─── LLM + Embedding setup ────────────────────────────────────────────────────

def setup_llama_settings() -> None:
    """Configure LlamaIndex global settings for LLM and embeddings."""
    router_key = os.environ.get("OPENROUTER_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")
    model = os.environ.get("LLM_MODEL", "gpt-4o-mini")

    if openai_key:
        Settings.llm = LlamaOpenAI(model=model, api_key=openai_key)
        Settings.embed_model = OpenAIEmbedding(
            model="text-embedding-3-small", api_key=openai_key
        )
    elif router_key:
        # OpenRouter for LLM; local FastEmbed for embeddings (no embedding endpoint on OpenRouter)
        if FastEmbedEmbedding is None:
            raise RuntimeError("FastEmbedEmbedding not installed. Run: pip install llama-index-embeddings-fastembed")
        Settings.llm = LlamaOpenAI(
            model=model,
            api_key=router_key,
            api_base="https://openrouter.ai/api/v1",
        )
        Settings.embed_model = FastEmbedEmbedding(
            model_name="BAAI/bge-small-en-v1.5"  # downloads ~130MB on first run
        )
    else:
        raise RuntimeError("Set OPENAI_API_KEY or OPENROUTER_API_KEY.")


setup_llama_settings()


# ─── Persistent Chroma Vector Store ───────────────────────────────────────────

def build_vector_index() -> VectorStoreIndex:
    """Create or reload the persistent Chroma-backed vector index."""
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = chroma_client.get_or_create_collection(
        "agent_memories",
        metadata={"hnsw:space": "cosine"},
    )
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # Load existing nodes if the collection already has data
    if collection.count() > 0:
        print(f"📂 Loaded {collection.count()} memories from Chroma ({CHROMA_DIR})")
        index = VectorStoreIndex.from_vector_store(
            vector_store, storage_context=storage_context
        )
    else:
        print("📂 Fresh Chroma store — no prior memories.")
        index = VectorStoreIndex([], storage_context=storage_context)

    return index


index = build_vector_index()
retriever = index.as_retriever(similarity_top_k=5)


# ─── Memory tools ─────────────────────────────────────────────────────────────

def save_memory(content: str, tags: str = "") -> str:
    """
    Save an important fact or piece of information to long-term semantic memory.
    Use this whenever the user shares preferences, names, goals, projects, or key facts.
    """
    node = TextNode(
        text=content,
        metadata={
            "tags": tags,
            "saved_at": datetime.now().isoformat(),
        },
    )
    index.insert_nodes([node])
    return f"✅ Memory saved: {content[:120]}"


def search_memory(query: str) -> str:
    """
    Search long-term semantic memory for information relevant to the query.
    Call this at the start of every response to check what you already know.
    """
    nodes = retriever.retrieve(query)
    if not nodes:
        return "No relevant memories found."
    return "\n".join(
        f"[relevance:{n.score:.2f}] {n.text}"
        for n in nodes
        if (n.score or 0) > 0.3
    ) or "No sufficiently relevant memories found."


def list_memories() -> str:
    """List all memories currently stored (useful for auditing what the agent knows)."""
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = chroma_client.get_or_create_collection("agent_memories")
    count = collection.count()
    if count == 0:
        return "Memory store is empty."
    results = collection.get(limit=50, include=["documents", "metadatas"])
    lines = []
    for doc, meta in zip(results["documents"], results["metadatas"]):
        tags = meta.get("tags", "")
        saved = meta.get("saved_at", "")[:10]
        lines.append(f"[{saved}] [{tags or 'no tags'}] {doc[:100]}")
    return f"Stored memories ({count} total):\n" + "\n".join(lines)


def distill_memories() -> str:
    """
    Summarise and compress rarely-accessed memories to save space.
    Call this when memory feels cluttered or when the user asks to distill.
    """
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = chroma_client.get_or_create_collection("agent_memories")
    count = collection.count()
    if count < 8:
        return f"Only {count} memories stored — distillation not needed yet (threshold: 8)."

    results = collection.get(limit=count, include=["documents", "ids"])
    combined = "\n".join(f"- {d}" for d in results["documents"])

    # Use LLM to summarise
    summary_resp = Settings.llm.complete(
        f"Summarise these memories into 5 concise bullet points, preserving all unique facts:\n\n{combined}"
    )
    summary = summary_resp.text.strip()

    # Replace all old memories with the summary
    collection.delete(ids=results["ids"])
    save_memory(f"[Distilled summary — {datetime.now().strftime('%Y-%m-%d')}]\n{summary}", tags="distilled")

    return f"✅ Distilled {count} memories → 1 summary."


TOOLS = [
    FunctionTool.from_defaults(fn=save_memory),
    FunctionTool.from_defaults(fn=search_memory),
    FunctionTool.from_defaults(fn=list_memories),
    FunctionTool.from_defaults(fn=distill_memories),
]


# ─── Agent ────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a personal assistant with persistent long-term semantic memory.

At the START of every response:
1. Call search_memory to check what you already know relevant to the user's message.
2. Call save_memory to store any new important facts the user shares (name, preferences, projects, goals, decisions).

Be conversational and naturally reference what you remember. Never say "I don't remember" 
without first checking memory. Memories persist across sessions."""

memory = ChatMemoryBuffer.from_defaults(token_limit=4096)

agent = OpenAIAgent.from_tools(
    tools=TOOLS,
    system_prompt=SYSTEM_PROMPT,
    memory=memory,
    verbose=True,
)


# ─── Chat loop ────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 60)
    print("PERSISTENT MEMORY AGENT — LlamaIndex + ChromaDB")
    print("=" * 60)
    print(f"Memories stored in: {Path(CHROMA_DIR).resolve()}")
    print("Commands: 'distill' to compress memories, 'list' to view all, 'quit' to exit\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() == "quit":
            break
        if user_input.lower() == "distill":
            print(distill_memories())
            continue
        if user_input.lower() == "list":
            print(list_memories())
            continue

        response = agent.chat(user_input)
        print(f"\nAssistant: {response}\n")


if __name__ == "__main__":
    main()
