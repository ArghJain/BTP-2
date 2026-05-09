"""
Single LLM abstraction: Groq and Gemini (free tiers).
Python 3.11.2 compatible.
"""

import os
import re
from typing import Optional

from config import (
    LLM_PROVIDER,
    GROQ_API_KEY,
    GEMINI_API_KEY,
    GROQ_MODEL,
    GEMINI_MODEL,
    LLM_TIMEOUT,
)


def _groq_error_is_network(msg: str) -> bool:
    """True when Groq failed due to connectivity (fallback to another provider may work)."""
    if not msg.startswith("Groq API error:"):
        return False
    lower = msg.lower()
    return any(
        part in lower
        for part in (
            "connection error",
            "connection refused",
            "connection reset",
            "timed out",
            "timeout",
            "network",
            "failed to resolve",
            "name or service not known",
            "getaddrinfo",
            "ssl",
            "certificate",
            "10060",
            "10061",
            "unreachable",
        )
    )


def complete(
    system: str,
    user: str,
    model: Optional[str] = None,
) -> str:
    """
    Call configured LLM; return assistant text.
    Uses GROQ_API_KEY or GEMINI_API_KEY from env (or config).
    If Groq hits a network-style failure and Gemini is configured, tries Gemini once.
    Disable with LLM_AUTO_FALLBACK=0.
    """
    provider = (os.environ.get("LLM_PROVIDER") or LLM_PROVIDER).lower()
    fallback_ok = (os.environ.get("LLM_AUTO_FALLBACK") or "1").strip().lower() not in ("0", "false", "no")

    if provider == "groq":
        text = _groq_complete(system, user, model or GROQ_MODEL)
        gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or GEMINI_API_KEY
        if fallback_ok and _groq_error_is_network(text) and gemini_key:
            return _gemini_complete(system, user, model or GEMINI_MODEL)
        return text
    if provider == "gemini":
        return _gemini_complete(system, user, model or GEMINI_MODEL)
    return f"Unknown LLM_PROVIDER: {provider}. Set to groq or gemini."


def _groq_complete(system: str, user: str, model: str) -> str:
    key = os.environ.get("GROQ_API_KEY") or GROQ_API_KEY
    if not key:
        return "Error: GROQ_API_KEY is not set. Set it in environment or .env to use the agent."
    try:
        from groq import Groq
        client = Groq(api_key=key)
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.4,
            max_tokens=1500,
            timeout=LLM_TIMEOUT,
        )
        text = (resp.choices[0].message.content or "").strip()
        return text or "No response from model."
    except Exception as e:
        return f"Groq API error: {e!s}"


_GEMINI_FALLBACK_MODELS = (
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3-flash-preview",
)


def _gemini_is_model_missing_error(err: BaseException) -> bool:
    msg = str(err).lower()
    return "404" in msg and "not found" in msg


def _gemini_complete(system: str, user: str, model: str) -> str:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or GEMINI_API_KEY
    if not key:
        return "Error: GEMINI_API_KEY (or GOOGLE_API_KEY) is not set."
    try:
        import google.generativeai as genai

        genai.configure(api_key=key)
    except Exception as e:
        return f"Gemini API error: {e!s}"

    order: list[str] = []
    for m in (model, *_GEMINI_FALLBACK_MODELS):
        if m and m not in order:
            order.append(m)

    full = f"{system}\n\n{user}"
    last_err: Optional[BaseException] = None
    for mname in order:
        try:
            gemini = genai.GenerativeModel(mname)
            resp = gemini.generate_content(full)
            text = (resp.text or "").strip()
            return text or "No response from model."
        except Exception as e:
            last_err = e
            if _gemini_is_model_missing_error(e):
                continue
            return f"Gemini API error: {e!s}"

    return f"Gemini API error: {last_err!s}" if last_err else "Gemini API error: unknown failure."


def extract_json(text: str) -> Optional[dict]:
    """Try to extract a single JSON object from LLM text (handles markdown code blocks)."""
    text = text.strip()
    # Code block
    m = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
    if m:
        try:
            import json
            return json.loads(m.group(1))
        except Exception:
            pass
    # Raw {...}
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            import json
            return json.loads(m.group(0))
        except Exception:
            pass
    return None
