"""
Enterprise Process Assistant — Semantic Kernel
Demonstrates: Kernel, @kernel_function plugins, FunctionChoiceBehavior.Auto(),
              ChatHistory, multi-turn conversation with automatic plugin selection
Framework: semantic-kernel >= 1.0
Observability: Arize Phoenix via OpenAI instrumentor (SK calls OpenAI under the hood)
"""

import asyncio
import os
import sys
from pathlib import Path
from typing import Annotated

import semantic_kernel as sk
from openai import AsyncOpenAI
from semantic_kernel.connectors.ai.function_choice_behavior import FunctionChoiceBehavior
from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion
from semantic_kernel.connectors.ai.open_ai.prompt_execution_settings.open_ai_prompt_execution_settings import (
    OpenAIChatPromptExecutionSettings,
)
from semantic_kernel.contents import ChatHistory
from semantic_kernel.functions import kernel_function

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


# ─── Optional: Arize Phoenix observability ────────────────────────────────────
# import phoenix as px
# from openinference.instrumentation.openai import OpenAIInstrumentor
# session = px.launch_app()
# OpenAIInstrumentor().instrument()


# ─── Plugins ──────────────────────────────────────────────────────────────────

class EmailPlugin:
    """Compose and structure professional business emails."""

    @kernel_function(
        name="draft_email",
        description="Draft a professional business email given a subject, recipient context, and key points to convey.",
    )
    def draft_email(
        self,
        subject: Annotated[str, "The email subject line"],
        recipient_context: Annotated[str, "Who the recipient is and your relationship"],
        key_points: Annotated[str, "The main points or requests to include in the email"],
        tone: Annotated[str, "Tone of the email: professional, friendly, formal, urgent"] = "professional",
    ) -> str:
        # This plugin is invoked by the Kernel and its output fed back to the LLM
        # The LLM will fill in actual content — this defines the schema/intent
        return (
            f"EMAIL_DRAFT_REQUEST|subject={subject}|recipient={recipient_context}"
            f"|points={key_points}|tone={tone}"
        )


class DocumentPlugin:
    """Summarise, reformat, and analyse text documents."""

    @kernel_function(
        name="summarize_document",
        description="Summarise a long document or block of text into concise key bullet points.",
    )
    def summarize_document(
        self,
        text: Annotated[str, "The document or text to summarise"],
        max_bullets: Annotated[int, "Maximum number of bullet points in the summary"] = 5,
        focus: Annotated[str, "What aspect to focus on, e.g. 'action items', 'key decisions', 'risks'"] = "key points",
    ) -> str:
        return f"SUMMARIZE_REQUEST|text={text[:500]}...|bullets={max_bullets}|focus={focus}"

    @kernel_function(
        name="reformat_document",
        description="Reformat text into a specific structure: markdown report, executive brief, bullet list, or meeting notes.",
    )
    def reformat_document(
        self,
        text: Annotated[str, "The text to reformat"],
        target_format: Annotated[str, "Target format: markdown_report, executive_brief, bullet_list, meeting_notes"],
    ) -> str:
        return f"REFORMAT_REQUEST|text={text[:500]}...|format={target_format}"


class SchedulerPlugin:
    """Parse and structure scheduling and calendar requests."""

    @kernel_function(
        name="parse_meeting_request",
        description="Parse a natural language scheduling request and extract structured meeting details.",
    )
    def parse_meeting_request(
        self,
        request: Annotated[str, "The natural language scheduling or meeting request"],
    ) -> str:
        return f"SCHEDULE_REQUEST|text={request}"

    @kernel_function(
        name="check_conflicts",
        description="Check if a proposed meeting time has potential conflicts given a description of existing commitments.",
    )
    def check_conflicts(
        self,
        proposed_time: Annotated[str, "The proposed meeting time (e.g. 'Tuesday 3pm')"],
        existing_commitments: Annotated[str, "Description of known commitments that week"],
    ) -> str:
        return f"CONFLICT_CHECK|time={proposed_time}|commitments={existing_commitments}"


class DataPlugin:
    """Analyse and interpret structured data."""

    @kernel_function(
        name="analyse_metrics",
        description="Analyse a set of business metrics or KPIs and provide insights, trends, and recommendations.",
    )
    def analyse_metrics(
        self,
        metrics_data: Annotated[str, "The metrics data as text, CSV, or JSON"],
        context: Annotated[str, "Business context: what these metrics represent"] = "",
    ) -> str:
        return f"METRICS_REQUEST|data={metrics_data}|context={context}"


# ─── Kernel setup ─────────────────────────────────────────────────────────────

async def build_kernel() -> sk.Kernel:
    """Create a Semantic Kernel instance wired to OpenAI (or OpenRouter)."""
    router_key = os.environ.get("OPENROUTER_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")
    model = os.environ.get("LLM_MODEL", "gpt-4o-mini")

    if router_key:
        async_client = AsyncOpenAI(
            api_key=router_key,
            base_url="https://openrouter.ai/api/v1",
            default_headers={
                "HTTP-Referer": "https://localhost",
                "X-Title": "agentic-ai-portfolio",
            },
        )
    elif openai_key:
        async_client = AsyncOpenAI(api_key=openai_key)
    else:
        raise RuntimeError("Set OPENROUTER_API_KEY or OPENAI_API_KEY.")

    kernel = sk.Kernel()
    service = OpenAIChatCompletion(
        ai_model_id=model,
        async_client=async_client,
        service_id="chat",
    )
    kernel.add_service(service)

    # Register all plugins
    kernel.add_plugin(EmailPlugin(), plugin_name="Email")
    kernel.add_plugin(DocumentPlugin(), plugin_name="Document")
    kernel.add_plugin(SchedulerPlugin(), plugin_name="Scheduler")
    kernel.add_plugin(DataPlugin(), plugin_name="Data")

    return kernel


# ─── Assistant ────────────────────────────────────────────────────────────────

async def run_assistant() -> None:
    """Run the multi-turn enterprise assistant with automatic plugin selection."""
    print("=" * 60)
    print("ENTERPRISE PROCESS ASSISTANT — Semantic Kernel")
    print("=" * 60)
    print("Plugins: Email · Document · Scheduler · Data")
    print("The kernel automatically selects the right plugin for each request.")
    print("Type 'quit' to exit.\n")

    kernel = await build_kernel()

    # Execution settings — FunctionChoiceBehavior.Auto lets the kernel
    # automatically decide when and which plugins to invoke
    settings = OpenAIChatPromptExecutionSettings(
        service_id="chat",
        max_tokens=2048,
        temperature=0.3,
        function_choice_behavior=FunctionChoiceBehavior.Auto(),
    )

    chat_history = ChatHistory()
    chat_history.add_system_message(
        "You are an intelligent enterprise process assistant. "
        "You help with: drafting professional emails, summarising and reformatting documents, "
        "parsing scheduling requests, and analysing business metrics. "
        "Use the available plugins to complete tasks. Be concise, professional, and actionable."
    )

    chat_service = kernel.get_service("chat")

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

        chat_history.add_user_message(user_input)

        response = await chat_service.get_chat_message_content(
            chat_history=chat_history,
            settings=settings,
            kernel=kernel,
        )

        print(f"\nAssistant: {response}\n")
        chat_history.add_assistant_message(str(response))


# ─── Demo mode (non-interactive) ──────────────────────────────────────────────

async def run_demo() -> None:
    """Run a scripted demo showcasing all four plugins."""
    print("=" * 60)
    print("ENTERPRISE PROCESS ASSISTANT — Demo Mode")
    print("=" * 60)

    kernel = await build_kernel()
    settings = OpenAIChatPromptExecutionSettings(
        service_id="chat",
        max_tokens=1500,
        temperature=0.3,
        function_choice_behavior=FunctionChoiceBehavior.Auto(),
    )
    chat_service = kernel.get_service("chat")

    demo_requests = [
        "Draft a professional email to our CTO, Sarah Chen, requesting approval for a $50k budget increase for AI tooling. Key points: we're hitting capacity limits, three vendors are ready to quote, and we need a decision by end of Q3.",
        "Summarise this into 4 action-item bullet points: 'The Q3 planning meeting covered three main areas. First, the engineering team confirmed the new API will ship by Sept 30th but needs two additional backend engineers. Second, marketing wants to launch the campaign two weeks earlier than planned, which creates a dependency on the API. Third, the customer success team flagged that three enterprise clients are waiting on the SSO feature before renewing contracts worth $2.4M combined.'",
        "I need to schedule a 90-minute architecture review with the platform team. I'm free Tuesday afternoon or Thursday morning next week. They're usually busy Monday mornings and Friday afternoons.",
        "Analyse these KPIs and give me insights: MRR: $840k (up 12% MoM), Churn: 3.2% (up from 2.1% last month), NPS: 42 (down from 51), New signups: 380 (up 8%). What's most urgent?",
    ]

    history = ChatHistory()
    history.add_system_message(
        "You are an intelligent enterprise process assistant. Use plugins to complete tasks accurately and professionally."
    )

    for request in demo_requests:
        print(f"\n{'─'*60}")
        print(f"📥 Request: {request[:80]}...")
        print(f"{'─'*60}")
        history.add_user_message(request)
        response = await chat_service.get_chat_message_content(
            chat_history=history,
            settings=settings,
            kernel=kernel,
        )
        print(f"\n{response}\n")
        history.add_assistant_message(str(response))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "demo"
    if mode == "chat":
        asyncio.run(run_assistant())
    else:
        asyncio.run(run_demo())
