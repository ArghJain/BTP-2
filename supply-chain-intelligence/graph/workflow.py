"""Build and cache the compiled LangGraph StateGraph."""

from langgraph.graph import END, START, StateGraph

from graph.nodes import (
    node_check_goal,
    node_clarify,
    node_execute,
    node_parse_prepare,
    node_report,
    route_after_check,
    route_after_parse,
)
from graph.state import OrchestratorState

_compiled_graph = None


def build_workflow():
    g = StateGraph(OrchestratorState)
    g.add_node("check_goal", node_check_goal)
    g.add_node("parse_prepare", node_parse_prepare)
    g.add_node("clarify", node_clarify)
    g.add_node("execute", node_execute)
    g.add_node("report", node_report)

    g.add_edge(START, "check_goal")
    g.add_conditional_edges(
        "check_goal",
        route_after_check,
        {END: END, "parse_prepare": "parse_prepare"},
    )
    g.add_conditional_edges(
        "parse_prepare",
        route_after_parse,
        {"clarify": "clarify", "execute": "execute"},
    )
    g.add_edge("clarify", END)
    g.add_edge("execute", "report")
    g.add_edge("report", END)
    return g.compile()


def get_compiled_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_workflow()
    return _compiled_graph
