"""
Intent runners and goal parsing: search → evaluate / ML tools.
Used by the LangGraph layer in graph/nodes.py. Python 3.11.2 compatible.
"""

import re
from typing import Any, Optional

from config import REGIONS
from llm.client import complete, extract_json
from agents.searcher import run as search_run
from agents.evaluator import run as evaluator_run

# Supported intents and slot names
INTENT_SHORTLIST = "shortlist_suppliers"
INTENT_RISK = "risk_explanation"
INTENT_DEMAND = "demand_forecast"
INTENT_LEAD_TIME = "lead_time"
INTENT_RISK_SCORE = "risk_score"
INTENT_ORDER_ANOMALY = "order_anomaly"
INTENT_SUPPLIER_TIER = "supplier_tier"
INTENT_CLARIFY = "clarify"
DEFAULT_MIN_TRUST = 0.45
DEFAULT_LIMIT = 10


def _heuristic_shortlist_slots(goal: str) -> dict[str, Any]:
    """
    Extract category, region, and limit from common shortlist phrasing when the LLM
    returns errors, prose, or JSON without slots (same message still triggers clarify).
    """
    out: dict[str, Any] = {}
    g = (goal or "").strip()
    if not g:
        return out

    m = re.search(
        r"\b(\d+)\s+([\w-]+)\s+suppliers?\s+in\s+(.+?)\s*(?:\.|$)",
        g,
        re.I | re.DOTALL,
    )
    if m:
        out["limit"] = int(m.group(1))
        out["category"] = m.group(2).lower()
        out["region"] = m.group(3).strip().strip("\"'")
        return _normalize_shortlist_region(out)

    m = re.search(
        r"\b(?:shortlist|find|get|top|list|need)\s+(\d+)\b",
        g,
        re.I,
    )
    if m:
        out["limit"] = int(m.group(1))

    m = re.search(r"\b([\w-]+)\s+suppliers?\s+in\s+(.+?)\s*(?:\.|$)", g, re.I | re.DOTALL)
    if m:
        cat = m.group(1).lower()
        if cat not in {"the", "a", "an", "some", "best", "top"}:
            out["category"] = cat
            out["region"] = m.group(2).strip().strip("\"'")
            return _normalize_shortlist_region(out)

    return out


def _normalize_shortlist_region(slots: dict[str, Any]) -> dict[str, Any]:
    r = slots.get("region")
    if not r or not isinstance(r, str):
        return slots
    r_clean = r.strip()
    for reg in REGIONS:
        if reg.lower() == r_clean.lower():
            slots["region"] = reg
            return slots
    if r_clean.lower() == "india":
        slots["region"] = "India"
    return slots


def parse_goal(goal: str) -> tuple[str, dict[str, Any]]:
    """
    Use LLM to extract intent and slots. Return (intent, slots).
    """
    system = """You are a goal parser for a supply chain platform (India-focused). Given the user's goal, output ONLY a JSON object with:
- "intent": one of "shortlist_suppliers", "risk_explanation", "demand_forecast", "lead_time", "risk_score", "order_anomaly", "supplier_tier"
- "slots": object with optional keys: category (e.g. steel, electronics), region (e.g. Maharashtra, Gujarat, Tamil Nadu, Karnataka, Delhi, West Bengal, Rajasthan, Uttar Pradesh, or India), limit (integer), supplier_id (integer), min_trust (float), horizon_weeks (integer for demand). If the user mentions a supplier by name like "Supplier_100_steel_Maharashtra_IN" or "Supplier_100", set supplier_id to the numeric part (e.g. 100).

Examples:
- "Shortlist 5 steel suppliers in Maharashtra" -> {"intent": "shortlist_suppliers", "slots": {"category": "steel", "region": "Maharashtra", "limit": 5}}
- "Why is supplier 42 risky?" -> {"intent": "risk_explanation", "slots": {"supplier_id": 42}}
- "Demand forecast for steel next 4 weeks" -> {"intent": "demand_forecast", "slots": {"category": "steel", "horizon_weeks": 4}}
- "Lead time for supplier 10" -> {"intent": "lead_time", "slots": {"supplier_id": 10}}
- "Risk score in Gujarat for electronics" -> {"intent": "risk_score", "slots": {"region": "Gujarat", "category": "electronics"}}
- "Risk score for all regions" or "Risk by region in India" -> {"intent": "risk_score", "slots": {"region": "India"}}
- "Is supplier 5's orders anomalous?" -> {"intent": "order_anomaly", "slots": {"supplier_id": 5}}
- "What tier is supplier 7?" -> {"intent": "supplier_tier", "slots": {"supplier_id": 7}}
Output only the JSON, no other text."""
    user = f"User goal: {goal}"
    out = complete(system, user)
    obj = extract_json(out)
    intent = INTENT_SHORTLIST
    slots: dict[str, Any] = {}

    if obj and isinstance(obj, dict):
        intent = obj.get("intent") or INTENT_SHORTLIST
        raw = obj.get("slots")
        slots = dict(raw) if isinstance(raw, dict) else {}
        # Some models put slot fields at the top level instead of under "slots".
        for key in ("category", "region", "limit", "supplier_id", "min_trust", "horizon_weeks"):
            if key in obj and obj[key] is not None:
                if key not in slots or slots.get(key) in (None, ""):
                    slots[key] = obj[key]

    h = _heuristic_shortlist_slots(goal)
    if intent == INTENT_SHORTLIST:
        for k, v in h.items():
            if k not in slots or slots.get(k) in (None, ""):
                slots[k] = v
        if slots.get("limit") in (None, ""):
            slots["limit"] = 5

    return intent, slots


def run_shortlist(slots: dict[str, Any]) -> dict[str, Any]:
    """Execute shortlist_suppliers: search -> evaluate -> report."""
    category = slots.get("category")
    region = slots.get("region")
    limit = int(slots.get("limit") or DEFAULT_LIMIT)
    min_trust = float(slots.get("min_trust") or DEFAULT_MIN_TRUST)
    if limit > 50:
        limit = 50

    pool_size = min(max(limit * 5, 25), 80)
    candidates = search_run(category=category, region=region, limit=pool_size)
    shortlist = evaluator_run(candidates, min_trust=min_trust, exclude_anomaly=True)
    shortlist = shortlist[:limit]
    if len(shortlist) < limit and len(candidates) > len(shortlist):
        seen_ids = {s["supplier_id"] for s in shortlist}
        relaxed = evaluator_run(candidates, min_trust=0.35, exclude_anomaly=False)
        extra = [s for s in relaxed if s["supplier_id"] not in seen_ids]
        combined = shortlist + extra
        combined.sort(key=lambda x: x["trust_score"], reverse=True)
        shortlist = combined[:limit]

    data = {
        "shortlist": [
            {
                "supplier_id": s["supplier_id"],
                "name": s["name"],
                "category": s["category"],
                "region": s["region"],
                "trust_score": round(s["trust_score"], 3),
                "is_anomaly": s["is_anomaly"],
            }
            for s in shortlist
        ],
        "total_found": len(shortlist),
        "candidates_evaluated": len(candidates),
    }
    return {"intent": INTENT_SHORTLIST, "data": data, "raw_shortlist": shortlist}


def run_risk_explanation(slots: dict[str, Any], goal: str) -> dict[str, Any]:
    """Execute risk_explanation: get supplier -> evaluate -> report."""
    from tools.db import get_supplier_by_id
    supplier_id = slots.get("supplier_id")
    if supplier_id is None:
        return {"intent": INTENT_RISK, "data": {"error": "No supplier_id in slots"}, "raw_shortlist": []}
    sid = int(supplier_id)
    supplier = get_supplier_by_id(sid)
    if not supplier:
        return {"intent": INTENT_RISK, "data": {"error": f"Supplier {sid} not found"}, "raw_shortlist": []}
    evaluated = evaluator_run([supplier], min_trust=0.0, exclude_anomaly=False)
    if not evaluated:
        data = {"error": "Could not evaluate supplier (Trust API may be down)"}
    else:
        e = evaluated[0]
        data = {
            "supplier_id": e["supplier_id"],
            "name": e["name"],
            "trust_score": round(e["trust_score"], 3),
            "is_anomaly": e["is_anomaly"],
            "summary": e.get("explanation_summary"),
            "strengths": e.get("strengths"),
            "weaknesses": e.get("weaknesses"),
        }
    return {"intent": INTENT_RISK, "data": data, "raw_shortlist": evaluated}


def run_demand_forecast(slots: dict[str, Any]) -> dict[str, Any]:
    """Run demand forecast by category."""
    from tools.demand_forecast import demand_forecast
    category = (slots.get("category") or "steel").lower()
    horizon = int(slots.get("horizon_weeks") or 2)
    out = demand_forecast(category, horizon_weeks=horizon)
    if out is None:
        return {"intent": INTENT_DEMAND, "data": {"error": "Demand model not available. Run models/train_ml_models.py."}, "raw_shortlist": []}
    return {"intent": INTENT_DEMAND, "data": out, "raw_shortlist": []}


def run_lead_time(slots: dict[str, Any]) -> dict[str, Any]:
    """Run lead time prediction for supplier or category/region."""
    from tools.lead_time import lead_time_predict
    supplier_id = slots.get("supplier_id")
    category = slots.get("category")
    region = slots.get("region")
    out = lead_time_predict(supplier_id=supplier_id, category=category, region=region)
    if out is None:
        return {"intent": INTENT_LEAD_TIME, "data": {"error": "Lead time model not available. Run models/train_ml_models.py."}, "raw_shortlist": []}
    return {"intent": INTENT_LEAD_TIME, "data": out, "raw_shortlist": []}


def run_risk_score(slots: dict[str, Any]) -> dict[str, Any]:
    """Run disruption/risk score by region (and optional category). If region is India, return risk for all regions."""
    from tools.risk_score import risk_score
    region = slots.get("region")
    category = slots.get("category")
    if not region or str(region).strip().lower() == "india":
        rows = []
        for r in REGIONS:
            out = risk_score(r, category=category)
            if out:
                rows.append({"region": out["region"], "risk_score": out["risk_score"], "risk_level": out.get("risk_level", "")})
        if not rows:
            return {"intent": INTENT_RISK_SCORE, "data": {"error": "Risk model not available."}, "raw_shortlist": []}
        return {"intent": INTENT_RISK_SCORE, "data": {"regions": [x["region"] for x in rows], "risk_scores": [x["risk_score"] for x in rows], "risk_levels": [x["risk_level"] for x in rows], "by_region": rows}, "raw_shortlist": []}
    out = risk_score(region, category=category)
    if out is None:
        return {"intent": INTENT_RISK_SCORE, "data": {"error": "Risk model not available. Run models/train_ml_models.py."}, "raw_shortlist": []}
    return {"intent": INTENT_RISK_SCORE, "data": out, "raw_shortlist": []}


def run_order_anomaly(slots: dict[str, Any]) -> dict[str, Any]:
    """Run order anomaly check for a supplier."""
    from tools.order_anomaly import order_anomaly
    supplier_id = slots.get("supplier_id")
    if supplier_id is None:
        return {"intent": INTENT_ORDER_ANOMALY, "data": {"error": "supplier_id required"}, "raw_shortlist": []}
    out = order_anomaly(int(supplier_id))
    if out is None:
        return {"intent": INTENT_ORDER_ANOMALY, "data": {"error": "Order anomaly model not available. Run models/train_ml_models.py."}, "raw_shortlist": []}
    return {"intent": INTENT_ORDER_ANOMALY, "data": out, "raw_shortlist": []}


def run_supplier_tier(slots: dict[str, Any]) -> dict[str, Any]:
    """Run supplier tier (A/B/C) for a supplier."""
    from tools.supplier_tier import supplier_tier
    supplier_id = slots.get("supplier_id")
    if supplier_id is None:
        return {"intent": INTENT_SUPPLIER_TIER, "data": {"error": "supplier_id required"}, "raw_shortlist": []}
    out = supplier_tier(supplier_id=int(supplier_id))
    if out is None:
        return {"intent": INTENT_SUPPLIER_TIER, "data": {"error": "Tier model not available. Run models/train_ml_models.py."}, "raw_shortlist": []}
    return {"intent": INTENT_SUPPLIER_TIER, "data": out, "raw_shortlist": []}


def _supplier_id_from_goal(goal: str) -> Optional[int]:
    """Extract supplier ID from goal text, e.g. Supplier_100_steel_Maharashtra_IN or supplier 100."""
    s = (goal or "").strip()
    m = re.search(r"Supplier_(\d+)(?:_|$)", s, re.IGNORECASE)
    if m:
        return int(m.group(1))
    m = re.search(r"supplier\s*(?:id\s*)?(\d+)", s, re.IGNORECASE)
    if m:
        return int(m.group(1))
    return None
