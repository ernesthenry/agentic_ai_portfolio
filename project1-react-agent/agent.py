"""
ReAct Agent — LangChain
Demonstrates: create_react_agent, AgentExecutor, @tool decorator,
              real Tavily web search, real file I/O, real Python execution
Framework: LangChain >= 0.3 + langchain-openai + langchain-community
Observability: Set LANGCHAIN_TRACING_V2=true + LANGCHAIN_API_KEY for LangSmith tracing
"""

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from langchain.agents import AgentExecutor, create_react_agent
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


# ─── LLM setup (OpenRouter or OpenAI) ─────────────────────────────────────────

def build_llm() -> ChatOpenAI:
    router_key = os.environ.get("OPENROUTER_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")
    model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    if router_key:
        return ChatOpenAI(
            model=model,
            api_key=router_key,
            base_url="https://openrouter.ai/api/v1",
            default_headers={
                "HTTP-Referer": "https://localhost",
                "X-Title": "agentic-ai-portfolio",
            },
        )
    if openai_key:
        return ChatOpenAI(model=model, api_key=openai_key)
    raise RuntimeError("Set OPENROUTER_API_KEY or OPENAI_API_KEY.")


llm = build_llm()


# ─── Tools ────────────────────────────────────────────────────────────────────

# Real web search via Tavily (set TAVILY_API_KEY — free tier at https://tavily.com)
web_search = TavilySearchResults(
    max_results=5,
    include_answer=True,
    include_raw_content=False,
    name="web_search",
    description="Search the web for up-to-date information on any topic. Returns real search results.",
)


@tool
def read_file(path: str) -> str:
    """Read the full contents of a local file."""
    try:
        return Path(path).read_text()
    except FileNotFoundError:
        return f"Error: File '{path}' not found."
    except Exception as e:
        return f"Error reading file: {e}"


@tool
def write_file(path: str, content: str) -> str:
    """Write content to a local file, creating parent directories as needed."""
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return f"Wrote {len(content)} characters to '{path}'."
    except Exception as e:
        return f"Error writing file: {e}"


@tool
def run_python(code: str) -> str:
    """Execute a Python code snippet in a subprocess and return its stdout/stderr."""
    try:
        result = subprocess.run(
            ["python3", "-c", code],
            capture_output=True,
            text=True,
            timeout=15,
        )
        return f"Output:\n{result.stdout or result.stderr or '(no output)'}"
    except subprocess.TimeoutExpired:
        return "Error: Execution timed out (15s limit)."
    except Exception as e:
        return f"Error: {e}"


@tool
def get_datetime() -> str:
    """Get the current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


TOOLS = [web_search, read_file, write_file, run_python, get_datetime]


# ─── ReAct prompt ─────────────────────────────────────────────────────────────

REACT_PROMPT = PromptTemplate.from_template(
    """You are a helpful AI assistant with access to tools. Think step by step.

Available tools:
{tools}

Use this exact format:

Question: the input question you must answer
Thought: consider what to do next
Action: the action to take, must be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (Thought/Action/Action Input/Observation can repeat)
Thought: I now know the final answer
Final Answer: the final answer to the original question

Begin!

Question: {input}
Thought:{agent_scratchpad}"""
)


# ─── Agent & Executor ─────────────────────────────────────────────────────────

agent = create_react_agent(llm=llm, tools=TOOLS, prompt=REACT_PROMPT)

agent_executor = AgentExecutor(
    agent=agent,
    tools=TOOLS,
    verbose=True,
    max_iterations=10,
    handle_parsing_errors=True,
    return_intermediate_steps=True,
)


def run_agent(task: str) -> str:
    """Run the LangChain ReAct agent on a task and return the final answer."""
    print(f"\n{'='*60}")
    print(f"TASK: {task}")
    print(f"{'='*60}\n")
    result = agent_executor.invoke({"input": task})
    steps = result.get("intermediate_steps", [])
    print(f"\n✅ Completed in {len(steps)} step(s)")
    return result["output"]


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tasks = [
        "What are the top 3 most popular Python web frameworks right now? "
        "Search the web, then save a summary to python_frameworks.txt",
        "What is today's date? Calculate the first 10 Fibonacci numbers "
        "using Python and save the results to fibonacci.txt",
    ]
    for task in tasks:
        result = run_agent(task)
        print(f"\n📋 FINAL ANSWER:\n{result}\n")
        print("=" * 60 + "\n")
