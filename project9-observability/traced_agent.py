"""
Observability & Tracing — Arize Phoenix
Demonstrates: OpenTelemetry spans, OpenAI auto-instrumentation,
              custom business-logic spans, span attribute inspection,
              real-time trace UI at localhost:6006
Framework: Arize Phoenix >= 4.0 + openinference-instrumentation-openai
"""

import json
import os
import sys
import time
from pathlib import Path

import phoenix as px
from openinference.instrumentation.openai import OpenAIInstrumentor
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from shared_llm import build_openai_compat_client, get_chat_model


# ─── Launch Phoenix UI ────────────────────────────────────────────────────────

session = px.launch_app()
print(f"\n🔭 Phoenix UI running at: {session.url}")
print("   Open the link above to see live traces as the agent runs.\n")

# ─── Wire OTEL → Phoenix ──────────────────────────────────────────────────────

phoenix_endpoint = f"{session.url}v1/traces"
exporter = OTLPSpanExporter(endpoint=phoenix_endpoint)
provider = TracerProvider()
provider.add_span_processor(BatchSpanProcessor(exporter))
trace.set_tracer_provider(provider)

# Auto-instrument every OpenAI API call → becomes a span in Phoenix
OpenAIInstrumentor().instrument(tracer_provider=provider)

client = build_openai_compat_client()
MODEL = get_chat_model()
tracer = trace.get_tracer("agentic-portfolio.observability")


# ─── Tool definitions ─────────────────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_lookup",
            "description": "Look up a factual question from a curated knowledge base.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The question to look up"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Safely evaluate a mathematical expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression, e.g. '(15 * 17) + 42'"}
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "format_report",
            "description": "Format a set of findings into a structured markdown report.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "findings": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title", "findings"],
            },
        },
    },
]

KNOWLEDGE_BASE = {
    "python": "Python is the most popular language for AI/ML. Created by Guido van Rossum in 1991.",
    "langchain": "LangChain is an open-source framework for building LLM-powered applications, founded in 2022.",
    "langgraph": "LangGraph extends LangChain with stateful, graph-based multi-agent orchestration.",
    "crewai": "CrewAI is a multi-agent framework using an Agent/Task/Crew paradigm for role-based collaboration.",
    "autogen": "AutoGen is Microsoft's framework for conversational multi-agent systems with GroupChat.",
    "semantic kernel": "Semantic Kernel is Microsoft's enterprise SDK for integrating AI into .NET, Python, and Java apps.",
    "pydantic ai": "Pydantic AI provides type-safe agent building with result_type for guaranteed structured output.",
    "llama index": "LlamaIndex specialises in RAG, memory, and vector retrieval for LLM applications.",
    "arize phoenix": "Arize Phoenix is an open-source LLM observability platform using OpenTelemetry.",
    "deepeval": "DeepEval is a production LLM evaluation framework with GEval for LLM-as-judge scoring.",
    "opentelemetry": "OpenTelemetry (OTEL) is the industry standard for distributed tracing and observability.",
}


def execute_tool(name: str, args: dict) -> str:
    """Execute a tool call and return the result string."""
    if name == "web_lookup":
        query = args.get("query", "").lower()
        for key, value in KNOWLEDGE_BASE.items():
            if key in query:
                return value
        return f"No specific entry found for '{query}'. General AI knowledge applies."

    elif name == "calculate":
        try:
            # Restrict builtins for safety
            result = eval(args["expression"], {"__builtins__": {}})
            return str(round(float(result), 6))
        except Exception as e:
            return f"Calculation error: {e}"

    elif name == "format_report":
        title = args.get("title", "Report")
        findings = args.get("findings", [])
        lines = [f"# {title}", ""]
        for i, f in enumerate(findings, 1):
            lines.append(f"{i}. {f}")
        return "\n".join(lines)

    return f"Unknown tool: {name}"


# ─── Traced agent ─────────────────────────────────────────────────────────────

def run_traced_agent(task: str, task_id: str = "task") -> str:
    """
    Run a tool-calling agent with full OpenTelemetry instrumentation.
    Every LLM call is auto-captured by OpenAIInstrumentor.
    Custom spans wrap the overall agent run and each tool call.
    """
    with tracer.start_as_current_span(f"agent_run.{task_id}") as root_span:
        root_span.set_attribute("agent.task", task)
        root_span.set_attribute("agent.model", MODEL)
        start_time = time.time()

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a knowledgeable AI assistant. Use tools to answer questions accurately. "
                    "For multi-part questions, use multiple tools then synthesise a final answer."
                ),
            },
            {"role": "user", "content": task},
        ]

        iteration = 0
        for iteration in range(8):
            # This call is auto-instrumented — Phoenix sees it as an LLM span
            resp = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                max_tokens=800,
            )
            am = resp.choices[0].message
            messages.append(am.model_dump(exclude_none=True))

            if not am.tool_calls:
                final = (am.content or "").strip()
                elapsed = round(time.time() - start_time, 2)
                root_span.set_attribute("agent.iterations", iteration + 1)
                root_span.set_attribute("agent.latency_s", elapsed)
                root_span.set_attribute("agent.output_snippet", final[:200])
                return final

            # Instrument each tool call as its own child span
            for tc in am.tool_calls:
                args = json.loads(tc.function.arguments or "{}")
                with tracer.start_as_current_span(f"tool.{tc.function.name}") as tool_span:
                    tool_span.set_attribute("tool.name", tc.function.name)
                    tool_span.set_attribute("tool.input", json.dumps(args))
                    tool_start = time.time()
                    result = execute_tool(tc.function.name, args)
                    tool_span.set_attribute("tool.output", result[:500])
                    tool_span.set_attribute("tool.latency_ms", round((time.time() - tool_start) * 1000))
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })

        return "Max iterations reached."


# ─── Entry point ──────────────────────────────────────────────────────────────

DEMO_TASKS = [
    ("What is LangGraph and how does it differ from LangChain? Also, what is 2^10?", "task_1"),
    ("Look up CrewAI and AutoGen, then format a comparison report of their key differences.", "task_2"),
    ("What is Arize Phoenix and OpenTelemetry? Calculate (1024 * 768) + 42.", "task_3"),
    ("Explain DeepEval's GEval metric and Pydantic AI's result_type. What is 355/113?", "task_4"),
]

if __name__ == "__main__":
    print("=" * 60)
    print("OBSERVABILITY DEMO — Arize Phoenix + OpenTelemetry")
    print("=" * 60)
    print(f"Model: {MODEL}")
    print(f"Running {len(DEMO_TASKS)} traced agent tasks...\n")

    for task, task_id in DEMO_TASKS:
        print(f"\n{'─'*55}")
        print(f"📋 {task[:70]}...")
        print(f"{'─'*55}")
        result = run_traced_agent(task, task_id=task_id)
        print(f"✅ {result[:300]}")

    # Flush remaining spans to Phoenix before exit
    time.sleep(2)

    print(f"\n{'='*60}")
    print(f"🔭 All traces visible at: {session.url}")
    print("   Run analyze_traces.py to see the cost/latency report.")
    print(f"{'='*60}\n")

    input("Press Enter to stop Phoenix and exit...")
