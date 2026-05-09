"""
Reporter agent: turn structured data into narrative using LLM.
Python 3.11.2 compatible.
"""

from typing import Any

from llm.client import complete


def run(data: dict[str, Any], goal: str, intent: str) -> str:
    """
    Generate a short narrative from structured data (e.g. shortlist, risk explanation).
    """
    import json
    system = (
        "You are a supply chain analyst. Write a concise, professional summary "
        "based on the structured data provided. Use 2-5 sentences. Do not invent numbers; use only the data given."
    )
    user = f"User goal: {goal}\nIntent: {intent}\n\nStructured data:\n{json.dumps(data, indent=2)}\n\nWrite the summary:"
    return complete(system, user)
