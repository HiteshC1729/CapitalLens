"""Public interface for the dashboard and CLI: ``ask(question) -> AgentReport``."""

from __future__ import annotations

from capitallens.agent.graph import build_graph, finalize
from capitallens.agent.llm import LLM, GeminiLLM, RequestLimiter
from capitallens.agent.schemas import AgentReport
from capitallens.config.settings import Settings


class AgentNotConfiguredError(RuntimeError):
    """GEMINI_API_KEY is missing. Set it in the gitignored .env file."""


def gemini_from_settings(
    settings: Settings | None = None, limiter: RequestLimiter | None = None
) -> GeminiLLM:
    """``limiter`` lets a long-lived process (the dashboard) share one request budget."""
    settings = settings or Settings()
    if settings.gemini_api_key is None or not settings.gemini_api_key.get_secret_value():
        raise AgentNotConfiguredError("GEMINI_API_KEY is not set (add it to the project .env file)")
    limiter = limiter or RequestLimiter(
        rpm=settings.gemini_rpm, tpm=settings.gemini_tpm, max_requests=settings.gemini_max_requests
    )
    return GeminiLLM(
        settings.gemini_api_key.get_secret_value(),
        settings.gemini_model,
        thinking_level=settings.gemini_thinking_level,
        limiter=limiter,
    )


def ask(question: str, llm: LLM | None = None, settings: Settings | None = None) -> AgentReport:
    settings = settings or Settings()
    llm = llm or gemini_from_settings(settings)
    graph = build_graph(llm, settings.agent_max_iterations, settings.agent_max_tool_calls)
    state = graph.invoke({"question": question.strip()}, {"recursion_limit": 40})
    return finalize(question.strip(), state, llm.model)
