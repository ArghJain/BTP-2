"""
Public orchestrator API: run(goal), chat helpers, re-exports.

LangGraph workflow lives in graph/ (state, nodes, workflow); intent logic in runners.py.
Python 3.11.2 compatible.
"""

import re
from typing import Any

from llm.client import complete

from graph.workflow import get_compiled_graph
from runners import (
    DEFAULT_LIMIT,
    DEFAULT_MIN_TRUST,
    INTENT_CLARIFY,
    INTENT_DEMAND,
    INTENT_LEAD_TIME,
    INTENT_ORDER_ANOMALY,
    INTENT_RISK,
    INTENT_RISK_SCORE,
    INTENT_SHORTLIST,
    INTENT_SUPPLIER_TIER,
    parse_goal,
    run_demand_forecast,
    run_lead_time,
    run_order_anomaly,
    run_risk_explanation,
    run_risk_score,
    run_shortlist,
    run_supplier_tier,
)

__all__ = [
    "DEFAULT_LIMIT",
    "DEFAULT_MIN_TRUST",
    "INTENT_CLARIFY",
    "INTENT_DEMAND",
    "INTENT_LEAD_TIME",
    "INTENT_ORDER_ANOMALY",
    "INTENT_RISK",
    "INTENT_RISK_SCORE",
    "INTENT_SHORTLIST",
    "INTENT_SUPPLIER_TIER",
    "parse_goal",
    "run",
    "run_demand_forecast",
    "run_lead_time",
    "run_order_anomaly",
    "run_risk_explanation",
    "run_risk_score",
    "run_shortlist",
    "run_supplier_tier",
    "get_supplier_explanation",
    "chat_followup",
    "_parse_explain_supplier_request",
]


def run(goal: str) -> dict[str, Any]:
    """
    Parse goal, execute plan, generate narrative. Return:
    { "answer": str, "trace": list, "data": dict, "intent": str }
    """
    goal = (goal or "").strip()
    out = get_compiled_graph().invoke({"goal": goal})
    return {
        "answer": out.get("answer", ""),
        "trace": out.get("trace") or [],
        "data": out.get("data") or {},
        "intent": out.get("result_intent") or out.get("intent", ""),
    }


def get_supplier_explanation(supplier_id: int) -> str | None:
    """
    Fetch SHAP-based explanation from btp shap Trust API for a supplier.
    Returns formatted explanation text or None if not available.
    """
    from tools.db import get_supplier_by_id
    from tools.trust_api import predict as trust_predict
    supplier = get_supplier_by_id(supplier_id)
    if not supplier or not supplier.get("profile"):
        return None
    pred = trust_predict(supplier["profile"])
    if not pred:
        return None
    expl = pred.get("explanation") or {}
    trust_score = pred.get("trust_score", 0)
    parts = [
        f"**Supplier {supplier_id}** ({supplier.get('name', '')})",
        f"Trust score: {trust_score:.2f}",
        expl.get("trust_level", ""),
        expl.get("summary", ""),
    ]
    if expl.get("strengths"):
        parts.append("\n**Strengths:**")
        for s in expl["strengths"]:
            parts.append("  • " + s)
    if expl.get("weaknesses"):
        parts.append("\n**Areas to improve:**")
        for w in expl["weaknesses"]:
            parts.append("  • " + w)
    if expl.get("recommendations"):
        parts.append("\n**Recommendations:**")
        for r in expl["recommendations"]:
            parts.append("  • " + r)
    return "\n".join(parts) if parts else None


def _parse_explain_supplier_request(message: str) -> int | None:
    """If message asks to explain a supplier, return that supplier_id else None."""
    s = (message or "").strip().lower()
    m = re.search(r"supplier\s*(\d+)", s, re.IGNORECASE)
    if m:
        return int(m.group(1))
    m = re.search(r"explain\s+(\d+)|why\s+(\d+)|supplier\s+id\s*(\d+)", s, re.IGNORECASE)
    if m:
        return int(next(g for g in m.groups() if g))
    return None


def chat_followup(message: str, history: list[dict[str, str]], last_result: dict[str, Any]) -> str:
    """
    Answer a follow-up question using conversation history and last_result (no new search).
    """
    context_parts = [
        "The user previously received this answer from the supply chain platform:",
        last_result.get("answer", ""),
    ]
    data = last_result.get("data") or {}
    if data.get("shortlist"):
        context_parts.append("\nShortlist (summary): " + str(len(data["shortlist"])) + " suppliers.")
        for s in data["shortlist"][:5]:
            context_parts.append(f"  - {s.get('name', '')} (ID {s.get('supplier_id')}, trust {s.get('trust_score', 0):.2f})")
    if data.get("supplier_id") is not None:
        context_parts.append(
            f"\nSupplier risk: ID {data.get('supplier_id')}, trust {data.get('trust_score', 0):.2f}, "
            f"anomaly={data.get('is_anomaly')}. Summary: {data.get('summary', '')}"
        )

    system = """You are a helpful supply chain analyst. The user is having a conversation about a previous result from the platform. Use ONLY the context below (the last answer and data) to answer their follow-up question. Be concise (2-5 sentences). If they ask about a specific supplier by ID or rank, use the shortlist/risk data. Do not invent data. If the question cannot be answered from the context, say so and suggest they run a new query."""
    user_parts = ["Context from last result:\n" + "\n".join(context_parts)]
    for h in history[-6:]:
        role = h.get("role", "")
        content = (h.get("content") or "").strip()
        if not content:
            continue
        user_parts.append(f"{'User' if role == 'user' else 'Assistant'}: {content}")
    user_parts.append(f"User (follow-up): {message}")
    user_content = "\n\n".join(user_parts)
    return complete(system, user_content)
