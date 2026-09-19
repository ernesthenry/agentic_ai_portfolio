"""
Research Pipeline — LangGraph
Demonstrates: StateGraph, TypedDict state, nodes as agent functions,
              conditional edges (revise vs finish), MemorySaver checkpoint,
              real Tavily web search per research question
Framework: LangGraph >= 0.2 + LangChain >= 0.3
Observability: Set LANGCHAIN_TRACING_V2=true + LANGCHAIN_API_KEY for LangSmith graph tracing
"""

import json
import os
import sys
from pathlib import Path
from typing import TypedDict

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


# ─── LLM & Search setup ───────────────────────────────────────────────────────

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

# Real web search — set TAVILY_API_KEY (free tier at https://tavily.com)
tavily = TavilySearchResults(
    max_results=4,
    include_answer=True,
    include_raw_content=False,
)


# ─── Graph State ──────────────────────────────────────────────────────────────

class ResearchState(TypedDict):
    topic: str
    research_questions: list[str]   # planned by planner node
    search_results: list[str]       # gathered by researcher node via Tavily
    draft: str                      # written by writer node
    quality_score: float            # 0.0–1.0 from reviewer node
    reviewer_feedback: str          # reviewer's improvement notes
    final_report: str               # polished report after acceptance
    revision_count: int             # guard against infinite revision loops


# ─── Node: Planner ────────────────────────────────────────────────────────────

def plan_research(state: ResearchState) -> dict:
    """Break the topic into 3–5 focused, searchable research questions."""
    print("\n📋 [Planner] Generating research questions...")

    resp = llm.invoke([
        SystemMessage(content=(
            "You are a research planner. Given a topic, generate 3-5 focused, specific "
            "research questions designed for web search. Questions should be concrete enough "
            "to yield useful search results. Return ONLY a JSON array of question strings."
        )),
        HumanMessage(content=f"Topic: {state['topic']}"),
    ])

    try:
        raw = resp.content.strip().strip("```json").strip("```").strip()
        questions = json.loads(raw)
    except Exception:
        questions = [
            f"What is {state['topic']}?",
            f"Latest developments in {state['topic']} 2024",
            f"Best practices and challenges in {state['topic']}",
        ]

    for i, q in enumerate(questions, 1):
        print(f"  Q{i}: {q}")

    return {"research_questions": questions, "revision_count": 0}


# ─── Node: Researcher (Real Tavily Search) ────────────────────────────────────

def execute_research(state: ResearchState) -> dict:
    """Run real Tavily web searches for each research question."""
    print("\n🔍 [Researcher] Running web searches via Tavily...")

    results = []
    for q in state["research_questions"]:
        try:
            hits = tavily.invoke(q)
            # hits is a list of {"url": ..., "content": ...}
            combined = "\n".join(
                f"  Source: {h.get('url', '')}\n  {h.get('content', '')}"
                for h in hits[:3]
            )
            answer = hits[0].get("answer", "") if hits else ""
            result = (
                f"Question: {q}\n"
                + (f"Direct answer: {answer}\n" if answer else "")
                + f"Sources:\n{combined}"
            )
        except Exception as e:
            result = f"Question: {q}\nSearch failed: {e}"

        results.append(result)
        print(f"  ✓ Searched: {q[:70]}...")

    return {"search_results": results}


# ─── Node: Writer ─────────────────────────────────────────────────────────────

def write_draft(state: ResearchState) -> dict:
    """Synthesise real search results into a structured draft report."""
    revision = state.get("revision_count", 0)
    feedback = state.get("reviewer_feedback", "")
    print(f"\n✍️  [Writer] {'Revising' if revision > 0 else 'Writing'} draft (revision {revision})...")

    research_text = "\n\n---\n\n".join(state["search_results"])
    revision_note = (
        f"\n\nPrevious reviewer feedback to address:\n{feedback}" if feedback else ""
    )

    resp = llm.invoke([
        SystemMessage(content=(
            "You are a professional technical writer. Write a well-structured, engaging report "
            "based on the real search results provided. Include: Executive Summary, Key Findings "
            "(with sub-sections), and Conclusion. Use markdown formatting. Cite sources where relevant."
        )),
        HumanMessage(content=(
            f"Topic: {state['topic']}\n\nResearch results:\n{research_text}{revision_note}"
        )),
    ])

    return {"draft": resp.content.strip()}


# ─── Node: Reviewer ───────────────────────────────────────────────────────────

def review_draft(state: ResearchState) -> dict:
    """Score the draft for quality and provide specific improvement feedback."""
    print("\n🔎 [Reviewer] Evaluating draft quality...")

    resp = llm.invoke([
        SystemMessage(content=(
            "You are a senior editor. Evaluate this report on accuracy, depth, structure, and clarity. "
            "Respond ONLY with valid JSON: "
            '{"score": 0.0-1.0, "feedback": "specific actionable improvement notes"} '
            "Score >= 0.8 is acceptable for publication."
        )),
        HumanMessage(content=f"Topic: {state['topic']}\n\nDraft:\n{state['draft']}"),
    ])

    try:
        raw = resp.content.strip().strip("```json").strip("```").strip()
        parsed = json.loads(raw)
        score = float(parsed.get("score", 0.75))
        feedback = parsed.get("feedback", "")
    except Exception:
        score = 0.75
        feedback = "Unable to parse review — proceeding with current draft."

    icon = "✅" if score >= 0.8 else "🔄"
    print(f"  {icon} Quality score: {score:.2f}")
    if feedback:
        print(f"  Feedback: {feedback[:100]}...")

    return {
        "quality_score": score,
        "reviewer_feedback": feedback,
        "revision_count": state.get("revision_count", 0) + 1,
    }


# ─── Node: Finalise ───────────────────────────────────────────────────────────

def finalise_report(state: ResearchState) -> dict:
    """Accept the draft as the final report."""
    print("\n🏁 [Finaliser] Report accepted.")
    return {"final_report": state["draft"]}


# ─── Conditional Edge ─────────────────────────────────────────────────────────

def should_revise(state: ResearchState) -> str:
    """Route back to writer if quality < 0.8 and under revision limit."""
    max_revisions = 2
    if state["quality_score"] < 0.8 and state.get("revision_count", 0) < max_revisions:
        print(f"  ↩️  Requesting revision (score={state['quality_score']:.2f}, "
              f"attempt {state['revision_count']}/{max_revisions})")
        return "revise"
    print(f"  ➡️  Accepting report (score={state['quality_score']:.2f})")
    return "accept"


# ─── Build Graph ──────────────────────────────────────────────────────────────

def build_pipeline() -> StateGraph:
    workflow = StateGraph(ResearchState)

    workflow.add_node("planner",    plan_research)
    workflow.add_node("researcher", execute_research)
    workflow.add_node("writer",     write_draft)
    workflow.add_node("reviewer",   review_draft)
    workflow.add_node("finaliser",  finalise_report)

    workflow.set_entry_point("planner")
    workflow.add_edge("planner",    "researcher")
    workflow.add_edge("researcher", "writer")
    workflow.add_edge("writer",     "reviewer")
    workflow.add_conditional_edges(
        "reviewer",
        should_revise,
        {"revise": "writer", "accept": "finaliser"},
    )
    workflow.add_edge("finaliser", END)

    return workflow


# ─── Runner ───────────────────────────────────────────────────────────────────

def run_pipeline(topic: str) -> str:
    """Run the full research pipeline and return the final report."""
    print("=" * 60)
    print("RESEARCH PIPELINE — LangGraph + Tavily")
    print("=" * 60)
    print(f"\nTopic: {topic}\n")

    workflow = build_pipeline()
    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory)

    try:
        print("Graph structure:")
        print(app.get_graph().draw_ascii())
        print()
    except Exception:
        pass

    config = {"configurable": {"thread_id": "research-1"}}
    initial_state: ResearchState = {
        "topic": topic,
        "research_questions": [],
        "search_results": [],
        "draft": "",
        "quality_score": 0.0,
        "reviewer_feedback": "",
        "final_report": "",
        "revision_count": 0,
    }

    final_state = app.invoke(initial_state, config=config)

    print("\n" + "=" * 60)
    print(" FINAL REPORT\n")
    print(final_state["final_report"])
    print(f"\n✅ Quality score: {final_state['quality_score']:.2f} | "
          f"Revisions: {final_state['revision_count']}")
    return final_state["final_report"]


if __name__ == "__main__":
    topic = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else \
        "The impact of large language models on software engineering productivity in 2024"
    run_pipeline(topic)
