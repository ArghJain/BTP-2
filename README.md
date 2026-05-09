# Supply Chain Intelligence Platform

Agentic supply chain platform that uses your **Trust Score API** plus a supplier database. Ask goals in plain language; agents search, evaluate (trust + anomaly), and report. Works with **free LLM APIs** (Groq, Gemini). Built for **Python 3.11.2**.

## Architecture

- **Orchestrator (LangGraph)** — `orchestrator.py` compiles a **StateGraph** (`check_goal` → `parse_prepare` → clarify **or** `execute` → `report`). **`run(goal)`** invokes the graph and returns the same `{ answer, trace, data, intent }` as before. Intent runners (`run_shortlist`, …), agents, and tools are unchanged.
- **Agents:** Searcher (DB), Evaluator (Trust API), Reporter (LLM).
- **Tools:** SQLite supplier DB, HTTP client to your Trust API.

Details: **`docs/LANGGRAPH_WORKFLOW.md`**.

## Prerequisites

- **Python 3.11.2**
- Your **Trust Score backend** running (e.g. `python backend/backend.py` from `btp shap` on port 5000).
- A **free LLM API key**: [Groq](https://console.groq.com) or [Google AI (Gemini)](https://makersuite.google.com/app/apikey).

## Setup

```bash
cd supply-chain-intelligence
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
# source venv/bin/activate

pip install -r requirements.txt
```

### 1. Generate supplier data

```bash
python data/generate_data.py
```

Creates `data/suppliers.db` with 400 suppliers (categories: steel, electronics, chemicals, machinery, packaging, textiles; regions: EU, NA, APAC, LATAM).

### 2. Configure LLM (free tier)

**Option A – Groq (free)**  
Set in environment or `.env`:

```bash
set LLM_PROVIDER=groq
set GROQ_API_KEY=gsk_your_key_here
```

**Option B – Gemini (free)**  

```bash
set LLM_PROVIDER=gemini
set GEMINI_API_KEY=your_gemini_key_here
```

### 3. Trust API URL (optional)

If your Trust API is not on `http://localhost:5000`:

```bash
set TRUST_API_URL=http://your-host:5000
```

## Run

**Terminal 1 – Trust API (existing project)**  
From `btp shap/backend`:

```bash
python backend.py
```

**Terminal 2 – Intelligence Platform (API + Web UI)**  
From `supply-chain-intelligence`:

```bash
python run_backend.py
```
or: `python -m uvicorn api.main:app --host 0.0.0.0 --port 8000`

**Open http://localhost:8000** in your browser. Use the web UI to enter a goal, e.g.:

- *Shortlist 5 qualified steel suppliers in EU*
- *Find 10 electronics suppliers in APAC*
- *Why is supplier 42 risky?*

The same server serves the API (`/query`, `/health`) and the static web frontend (Tailwind CSS, no Streamlit required). For the legacy Streamlit UI, run `streamlit run frontend/app.py` and open port 8501.

## Project layout

```
supply-chain-intelligence/
  config.py           # TRUST_API_URL, LLM_PROVIDER, FEATURE_NAMES, etc.
  orchestrator.py     # run(goal), chat helpers, re-exports; calls graph/workflow
  runners.py          # parse_goal, run_shortlist, run_risk_*, … (intent logic)
  graph/
    state.py          # OrchestratorState
    nodes.py          # LangGraph node functions
    workflow.py       # build_workflow(), get_compiled_graph()
  docs/
    SCHEMA.md         # Database tables (reference)
    LANGGRAPH_WORKFLOW.md  # Graph nodes, state, edges, trace
  data/
    generate_data.py  # creates suppliers.db
    suppliers.db      # created by generate_data.py
  tools/
    db.py             # SQLite search_suppliers, get_supplier_by_id
    trust_api.py      # predict, anomaly, recommend, health
  llm/
    client.py         # complete() → Groq or Gemini; extract_json()
  agents/
    searcher.py       # search by category/region
    evaluator.py      # trust + anomaly per supplier
    reporter.py       # LLM narrative from data
  api/
    main.py           # FastAPI /query, /health + serves static UI
  static/
    index.html        # Web UI (Tailwind CSS, vanilla JS)
  frontend/
    app.py            # Optional Streamlit UI
  requirements.txt
  README.md
```

## Python version

Target: **Python 3.11.2**. Tested with 3.11.x. Uses standard library and type hints compatible with 3.11.
