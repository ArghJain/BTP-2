"""
Supply Chain Intelligence Platform - Streamlit UI.
Run from project root: streamlit run frontend/app.py
Python 3.11.2 compatible.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import requests
import streamlit as st

# Page config
st.set_page_config(
    page_title="Supply Chain Intelligence",
    page_icon="🔗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# API base (same host or env)
API_URL = "http://localhost:8000"

# High-contrast CSS: explicit backgrounds and text colors so content is always visible
st.markdown("""
<style>
    /* Force readable text in main and sidebar */
    .main, .main .block-container { background-color: #f1f5f9; }
    .main h1, .main h2, .main h3 { color: #0f172a !important; }
    .main p, .main span, .main label { color: #1e293b !important; }
    
    /* Goal input area - light card with dark text */
    .goal-card {
        background: #ffffff !important;
        border: 1px solid #cbd5e1;
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }
    
    /* Answer / result - always visible: white card, dark text */
    .result-card {
        background: #ffffff !important;
        color: #1e293b !important;
        border: 1px solid #cbd5e1;
        border-radius: 12px;
        padding: 1.5rem;
        margin-top: 0.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 6px -1px rgba(0,0,0,0.08);
    }
    .result-card p, .result-card div, .result-card span { color: #1e293b !important; }
    
    /* Sidebar - ensure labels and text are visible */
    [data-testid="stSidebar"] .stMarkdown { color: #334155 !important; }
    [data-testid="stSidebar"] label { color: #334155 !important; }
    
    /* Buttons */
    .stButton > button {
        font-weight: 600;
        border-radius: 8px;
        padding: 0.5rem 1.25rem;
        background: #2563eb !important;
        color: white !important;
        border: none;
    }
    .stButton > button:hover { background: #1d4ed8 !important; color: white !important; }
    
    /* Footer */
    footer { text-align: center; color: #64748b !important; font-size: 0.85rem; margin-top: 2rem; }
    
    /* Streamlit markdown inside our card - force text color */
    .main .stMarkdown { color: #1e293b !important; }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("# 🔗 Supply Chain Intelligence Platform")
st.markdown("Ask in plain language. Agents search suppliers, evaluate trust scores, and summarize results.")

# Sidebar
st.sidebar.markdown("### ⚙️ Settings")
api_url = st.sidebar.text_input("API URL", value=API_URL, help="Backend API base URL")
st.sidebar.markdown("---")
st.sidebar.markdown("**Example goals:**")
st.sidebar.markdown("- Shortlist 5 steel suppliers in Maharashtra")
st.sidebar.markdown("- Find 10 electronics suppliers in India")
st.sidebar.markdown("- Why is supplier 42 risky?")
st.sidebar.markdown("---")
st.sidebar.markdown("**Requirements:** Python 3.11.2 • Trust API (port 5000) • LLM: Groq or Gemini")

# Main: goal input
st.markdown('<div class="goal-card">', unsafe_allow_html=True)
goal = st.text_area(
    "Your goal",
    placeholder="e.g. Shortlist 5 steel suppliers in Maharashtra",
    height=100,
    key="goal_input",
)
run_clicked = st.button("Run")
st.markdown("</div>", unsafe_allow_html=True)

# Run orchestrator
if run_clicked and goal.strip():
    with st.spinner("Agents are working..."):
        try:
            r = requests.post(
                f"{api_url}/query",
                json={"goal": goal.strip()},
                timeout=120,
            )
            r.raise_for_status()
            out = r.json()
        except requests.exceptions.ConnectionError:
            st.error("Could not reach the API. Start the backend: `python run_backend.py` (from project root).")
            st.stop()
        except Exception as e:
            st.error(f"Request failed: {e}")
            st.stop()

    st.markdown("### 📋 Answer")
    answer_text = out.get("answer") or "No answer returned."
    # Escape HTML and newlines for safe display in high-contrast container
    import html
    safe = html.escape(answer_text).replace("\n", "<br>")
    st.markdown(
        f'<div class="result-card"><div style="color:#1e293b; line-height:1.6;">{safe}</div></div>',
        unsafe_allow_html=True,
    )

    data = out.get("data") or {}
    if data.get("shortlist"):
        st.markdown("### 📊 Shortlist")
        import pandas as pd
        rows = [
            {
                "ID": s.get("supplier_id"),
                "Name": s.get("name"),
                "Category": s.get("category"),
                "Region": s.get("region"),
                "Trust Score": f"{s.get('trust_score', 0):.2f}",
                "Anomaly": "Yes" if s.get("is_anomaly") else "No",
            }
            for s in data["shortlist"]
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    elif out.get("intent") == "shortlist_suppliers" and data.get("total_found") == 0:
        evaluated = data.get("candidates_evaluated", 0)
        st.info(
            f"**No suppliers met the criteria** (evaluated {evaluated} candidate(s)). "
            "Ensure the **Trust API** is running on port 5000 (from `btp shap/backend`: `python backend.py`). "
            "If it is running, try a different category (e.g. electronics, chemicals) or region (e.g. Gujarat, Tamil Nadu, Karnataka)."
        )

    if data.get("supplier_id") is not None and "error" not in data:
        st.markdown("### Supplier risk summary")
        c1, c2 = st.columns(2)
        with c1:
            st.metric("Trust Score", f"{data.get('trust_score', 0):.2f}")
        with c2:
            st.metric("Anomaly", "Yes" if data.get("is_anomaly") else "No")
        if data.get("weaknesses"):
            with st.expander("Weaknesses"):
                for w in data["weaknesses"]:
                    st.write(f"- {w}")
        if data.get("strengths"):
            with st.expander("Strengths"):
                for s in data["strengths"]:
                    st.write(f"- {s}")

    trace = out.get("trace") or []
    if trace:
        with st.expander("Trace (agent steps)"):
            for t in trace:
                st.markdown(f"**{t.get('step', '')}** — {t}")

elif run_clicked and not goal.strip():
    st.warning("Please enter a goal.")

# Footer
st.markdown("---")
st.markdown("Supply Chain Intelligence Platform • Agentic AI • Works with free LLM (Groq / Gemini)", unsafe_allow_html=True)
