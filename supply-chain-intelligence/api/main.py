"""
FastAPI backend for Supply Chain Intelligence Platform.
Run: uvicorn api.main:app --reload --port 8000
Open http://localhost:8000 for the web UI. Python 3.11.2 compatible.
"""

import sys
from pathlib import Path

# Ensure project root is on path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from orchestrator import run as orchestrator_run, chat_followup, get_supplier_explanation, _parse_explain_supplier_request
from tools.trust_api import health as trust_health
from tools.db import search_suppliers, add_supplier

STATIC_DIR = ROOT / "static"

app = FastAPI(
    title="Supply Chain Intelligence API",
    description="Agentic supply chain platform: LangGraph orchestrator (orchestrator.run), Trust Score API, agents and tools.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    goal: str


class QueryResponse(BaseModel):
    answer: str
    trace: list
    data: dict
    intent: str


class ChatMessage(BaseModel):
    role: str  # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[ChatMessage] = []
    last_result: dict | None = None  # { answer, data, intent } from previous run
    last_results: list[dict] | None = None  # last N results for conversation memory
    last_goal: str | None = None  # the message that produced last_result (for "same in X" context)


class ChatResponse(BaseModel):
    answer: str
    data: dict = {}
    intent: str = ""
    trace: list = []
    is_followup: bool = False


class AddSupplierRequest(BaseModel):
    name: str
    category: str
    region: str


@app.get("/health")
def health():
    return {"status": "ok", "service": "supply-chain-intelligence"}


@app.get("/trust-health")
def trust_health_check():
    ok = trust_health()
    return {"trust_api_available": ok}


@app.get("/explain_supplier/{supplier_id}")
def explain_supplier(supplier_id: int):
    """
    Get SHAP-based explanation from btp shap for a supplier by ID.
    Fetches supplier profile from DB, calls Trust API /predict (with SHAP), returns explanation.
    """
    try:
        text = get_supplier_explanation(supplier_id)
        if text is None:
            raise HTTPException(status_code=404, detail=f"Supplier {supplier_id} not found or Trust API unavailable")
        return {"supplier_id": supplier_id, "explanation": text}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    """Run the orchestrator on the user goal and return answer + trace + data."""
    try:
        result = orchestrator_run(req.goal)
        return QueryResponse(
            answer=result["answer"],
            trace=result["trace"],
            data=result["data"],
            intent=result["intent"],
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/suppliers")
def create_supplier(req: AddSupplierRequest):
    """Add a new supplier. Uses default profile if not provided."""
    try:
        supplier = add_supplier(
            name=(req.name or "").strip(),
            category=(req.category or "steel").strip(),
            region=(req.region or "Maharashtra").strip(),
        )
        return {
            "supplier_id": supplier["supplier_id"],
            "name": supplier["name"],
            "category": supplier["category"],
            "region": supplier["region"],
            "message": f"Supplier added with ID {supplier['supplier_id']}.",
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/suppliers/query")
def query_suppliers(
    name: str | None = None,
    category: str | None = None,
    region: str | None = None,
    limit: int = 50,
):
    """Query suppliers by name (partial), category, and/or region."""
    try:
        suppliers = search_suppliers(
            category=category.strip() if category else None,
            region=region.strip() if region else None,
            name_contains=name.strip() if name else None,
            limit=min(limit, 100),
        )
        return {
            "suppliers": [
                {
                    "supplier_id": s["supplier_id"],
                    "name": s["name"],
                    "category": s["category"],
                    "region": s["region"],
                }
                for s in suppliers
            ],
            "count": len(suppliers),
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """
    Chat: first message runs full orchestrator; follow-ups use LLM with last result context.
    """
    message = (req.message or "").strip()
    if not message:
        raise HTTPException(status_code=400, detail="Missing message")
    history = [{"role": m.role, "content": m.content} for m in req.history]
    last_result = req.last_result

    if last_result is None or not last_result:
        # First message: run full pipeline
        try:
            result = orchestrator_run(message)
            return ChatResponse(
                answer=result["answer"],
                data=result["data"],
                intent=result["intent"],
                trace=result["trace"],
                is_followup=False,
            )
        except FileNotFoundError as e:
            raise HTTPException(status_code=503, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    # Follow-up: if user asks to "explain supplier N", get SHAP explanation from btp shap
    try:
        supplier_id = _parse_explain_supplier_request(message)
        if supplier_id is not None:
            explanation = get_supplier_explanation(supplier_id)
            if explanation:
                return ChatResponse(
                    answer="**SHAP-based explanation (from btp shap):**\n\n" + explanation,
                    data=last_result.get("data", {}),
                    intent=last_result.get("intent", ""),
                    trace=[],
                    is_followup=True,
                )
        # Treat any other message as a NEW query: run full orchestrator so the user can
        # ask for risk profiles, shortlists, demand forecast, etc. without being told to "run a new query"
        result = orchestrator_run(message)
        return ChatResponse(
            answer=result["answer"],
            data=result["data"],
            intent=result["intent"],
            trace=result["trace"],
            is_followup=True,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Serve web UI: GET / returns index.html; /query stays as API
if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
