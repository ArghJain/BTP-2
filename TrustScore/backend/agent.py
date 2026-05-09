"""
AI Agent for Manufacturer Trust Evaluator.

Uses Groq LLM to answer user questions in natural language using
context from the dashboard (current profile, prediction, anomaly, recommendations).
"""

import os
import json


def build_context_text(context: dict) -> str:
    """Turn context dict into a concise text summary for the LLM."""
    parts = []

    user_input = context.get("user_input") or {}
    if user_input:
        parts.append("Current manufacturer profile (key metrics):")
        # Include a subset of interpretable fields
        key_fields = [
            "revenue_m", "profit_margin", "compliance_score", "cust_rating",
            "defect_rate", "warranty_claim_rate", "reg_violation_count",
            "trust_score"  # if already computed and passed back
        ]
        for k in key_fields:
            if k in user_input:
                v = user_input[k]
                parts.append(f"  - {k}: {v}")
        parts.append("")

    pred = context.get("last_prediction")
    if pred:
        score = pred.get("trust_score", 0)
        parts.append(f"Trust score (0-1): {score:.2f} ({score*100:.0f}/100)")
        expl = pred.get("explanation", {})
        if expl:
            parts.append(f"  Level: {expl.get('trust_level', 'N/A')}")
            if expl.get("strengths"):
                parts.append("  Strengths: " + "; ".join(expl["strengths"][:3]))
            if expl.get("weaknesses"):
                parts.append("  Weaknesses: " + "; ".join(expl["weaknesses"][:3]))
        parts.append("")

    anomaly = context.get("last_anomaly")
    if anomaly:
        parts.append(f"Anomaly check: {'ANOMALY' if anomaly.get('is_anomaly') else 'Normal'}")
        parts.append(f"  Reconstruction error: {anomaly.get('reconstruction_error', 0):.6f}")
        parts.append("")

    rec = context.get("last_recommendations")
    if rec and rec.get("neighbors"):
        parts.append("Similar manufacturers (top 5):")
        for n in rec["neighbors"][1:6]:  # skip self if rank 0
            parts.append(f"  - Index {n.get('index')}, similarity {n.get('similarity', 0):.2f}")
        parts.append("")

    global_shap = context.get("global_shap")
    if global_shap and global_shap.get("global_importance"):
        top = global_shap["global_importance"][:5]
        parts.append("Global feature importance (top 5): " + ", ".join(
            f"{x['feature']}({x['mean_abs_shap']:.3f})" for x in top
        ))

    return "\n".join(parts) if parts else "No analysis data available yet. Ask the user to run Prediction first."


def run_agent(message: str, context: dict, api_key: str = None) -> str:
    """
    Call Groq with user message and dashboard context; return assistant reply.

    context: dict with optional keys user_input, last_prediction, last_anomaly,
             last_recommendations, global_shap
    """
    api_key = api_key or os.environ.get("GROQ_API_KEY")
    if not api_key:
        return (
            "AI Assistant is not configured: GROQ_API_KEY is missing. "
            "Set it in the backend environment or in Streamlit secrets to enable the agent."
        )

    try:
        from groq import Groq
    except ImportError:
        return "Groq library is not installed. Run: pip install groq"

    context_text = build_context_text(context)

    system_prompt = """You are an expert assistant for a Manufacturer Trust Evaluation dashboard. You help users understand trust scores, anomalies, similar manufacturers, and what to improve.

You have access to the current manufacturer profile and the latest analysis results (trust score, SHAP explanation, anomaly flag, similar manufacturers). Use this context to answer concisely and helpfully.

Guidelines:
- Be concise (2-5 sentences unless the user asks for detail).
- Use the numbers from the context (trust score, strengths/weaknesses, anomaly status).
- If the user asks to "run full analysis" or "summarize", use the provided context—it is already up to date.
- Suggest concrete improvements when relevant (e.g. defect_rate, compliance).
- If no analysis data is in the context, suggest they run Prediction first.
"""

    user_content = f"""Context from the dashboard:
{context_text}

User question: {message}"""

    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=0.5,
            max_tokens=800,
        )
        reply = response.choices[0].message.content
        return reply.strip() if reply else "I couldn't generate a reply. Please try again."
    except Exception as e:
        return f"Sorry, the AI service returned an error: {str(e)}"
