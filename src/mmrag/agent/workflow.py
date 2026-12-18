"""LangGraph wiring of the agent (configs C and D).

    analyze -> route -> retrieve -> sufficiency --(insufficient, retries left)--> retrieve
                                              \\--(sufficient or no retries)--> generate -> verify -> END
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, StateGraph

from mmrag.agent.nodes import AgentNodes
from mmrag.agent.state import AgentState


def build_workflow(nodes: AgentNodes) -> Any:
    g = StateGraph(AgentState)
    g.add_node("analyze", nodes.analyze)
    g.add_node("route", nodes.route)
    g.add_node("retrieve", nodes.retrieve)
    g.add_node("sufficiency", nodes.sufficiency)
    g.add_node("generate", nodes.generate)
    g.add_node("verify", nodes.verify)
    g.set_entry_point("analyze")
    g.add_edge("analyze", "route")
    g.add_edge("route", "retrieve")
    g.add_edge("retrieve", "sufficiency")
    g.add_conditional_edges("sufficiency", lambda s: "retrieve" if s.get("pending") else "generate",
                            {"retrieve": "retrieve", "generate": "generate"})
    g.add_edge("generate", "verify")
    g.add_edge("verify", END)
    return g.compile()
