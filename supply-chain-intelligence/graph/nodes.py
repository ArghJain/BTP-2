"""LangGraph node callables: check_goal, parse, clarify, execute, report."""

from typing import Any, Literal

from langgraph.graph import END

from agents.reporter import run as reporter_run
from graph.state import OrchestratorState
from runners import (
    INTENT_CLARIFY,
    INTENT_DEMAND,
    INTENT_LEAD_TIME,
    INTENT_ORDER_ANOMALY,
    INTENT_RISK,
    INTENT_RISK_SCORE,
    INTENT_SHORTLIST,
    INTENT_SUPPLIER_TIER,
    _supplier_id_from_goal,
    parse_goal,
    run_demand_forecast,
    run_lead_time,
    run_order_anomaly,
    run_risk_explanation,
    run_risk_score,
    run_shortlist,
    run_supplier_tier,
)


def node_check_goal(state: OrchestratorState) -> dict[str, Any]:
    goal = (state.get("goal") or "").strip()
    if not goal:
        return {
            "answer": "Please provide a goal (e.g. Shortlist 5 steel suppliers in EU).",
            "trace": [],
            "data": {},
            "intent": "",
            "result_intent": "",
            "_route_from_check": "end_empty",
        }
    return {"goal": goal, "_route_from_check": "continue"}


def route_after_check(state: OrchestratorState):
    if state.get("_route_from_check") == "end_empty":
        return END
    return "parse_prepare"


def node_parse_prepare(state: OrchestratorState) -> dict[str, Any]:
    goal = state["goal"]
    intent, slots = parse_goal(goal)
    if intent == INTENT_RISK and slots.get("supplier_id") is None:
        sid = _supplier_id_from_goal(goal)
        if sid is not None:
            slots["supplier_id"] = sid

    trace_row = {"step": "parse", "intent": intent, "slots": slots}

    if intent == INTENT_SHORTLIST:
        has_category = bool(slots.get("category") and str(slots.get("category")).strip())
        has_region = bool(slots.get("region") and str(slots.get("region")).strip())
        if not has_category or not has_region:
            return {
                "intent": intent,
                "slots": slots,
                "trace": [trace_row],
                "_route_from_parse": "clarify",
            }

    return {
        "intent": intent,
        "slots": slots,
        "trace": [trace_row],
        "_route_from_parse": "execute",
    }


def route_after_parse(state: OrchestratorState) -> Literal["clarify", "execute"]:
    return state.get("_route_from_parse") or "execute"


def node_clarify(state: OrchestratorState) -> dict[str, Any]:
    slots = state["slots"]
    has_category = bool(slots.get("category") and str(slots.get("category")).strip())
    has_region = bool(slots.get("region") and str(slots.get("region")).strip())
    missing = []
    if not has_category:
        missing.append("category (e.g. steel, electronics, chemicals)")
    if not has_region:
        missing.append("region (e.g. Maharashtra, Karnataka, or India for all)")
    answer = "Which " + " and ".join(missing) + " would you like? For example: \"Shortlist 5 steel suppliers in Maharashtra\" or \"Find 10 electronics suppliers in India\"."
    data = {
        "clarify": True,
        "missing": "category"
        if not has_category
        else "region"
        if not has_region
        else "category,region",
    }
    return {
        "answer": answer,
        "data": data,
        "intent": INTENT_CLARIFY,
        "result_intent": INTENT_CLARIFY,
        "trace": [{"step": "clarify"}],
    }


def node_execute(state: OrchestratorState) -> dict[str, Any]:
    intent = state["intent"]
    slots = state["slots"]
    goal = state["goal"]

    if intent == INTENT_RISK:
        result = run_risk_explanation(slots, goal)
    elif intent == INTENT_DEMAND:
        result = run_demand_forecast(slots)
    elif intent == INTENT_LEAD_TIME:
        result = run_lead_time(slots)
    elif intent == INTENT_RISK_SCORE:
        result = run_risk_score(slots)
    elif intent == INTENT_ORDER_ANOMALY:
        result = run_order_anomaly(slots)
    elif intent == INTENT_SUPPLIER_TIER:
        result = run_supplier_tier(slots)
    else:
        result = run_shortlist(slots)

    data = result.get("data") or {}
    return {
        "data": data,
        "result_intent": result.get("intent", intent),
        "trace": [{"step": "execute", "result_keys": list(data.keys())}],
    }


def node_report(state: OrchestratorState) -> dict[str, Any]:
    data = state.get("data") or {}
    goal = state["goal"]
    rep_intent = state.get("result_intent") or state.get("intent", "")
    if data.get("error"):
        answer = data["error"]
    else:
        answer = reporter_run(data, goal=goal, intent=rep_intent)
    return {
        "answer": answer,
        "trace": [{"step": "report", "done": True}],
    }
