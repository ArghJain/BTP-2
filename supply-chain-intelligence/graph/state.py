"""LangGraph orchestrator state schema."""

import operator
from typing import Annotated, Any, Literal, TypedDict


class OrchestratorState(TypedDict, total=False):
    goal: str
    intent: str
    slots: dict[str, Any]
    trace: Annotated[list[dict[str, Any]], operator.add]
    data: dict[str, Any]
    answer: str
    result_intent: str
    _route_from_check: Literal["end_empty", "continue"]
    _route_from_parse: Literal["clarify", "execute"]
