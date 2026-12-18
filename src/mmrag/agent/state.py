"""Agent state passed between LangGraph nodes."""

from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    question: str
    config: str                      # "C" or "D"
    analysis: dict[str, Any]         # kind, subqueries, safety_relevant
    pending: list[tuple[str, str]]   # tool calls to run next: (tool name, query)
    queries: list[str]               # every query searched, in order
    per_query: dict[str, list[str]]  # query -> ranked ids it returned
    scores: dict[str, float]         # id -> best cross-encoder score seen
    first_seen: list[str]            # every retrieved id, in order of first retrieval
    advisories: list[str]            # D: advisories reached by graph_expand (ranked)
    graph_reasons: dict[str, str]
    retries: int
    sufficient: bool
    trace: list[Any]                 # TraceStep objects
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    generation: Any                  # Generation
    context: Any                     # Context
