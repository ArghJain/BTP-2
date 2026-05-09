# LangGraph workflow (Supply Chain Intelligence)

This document describes how **LangGraph** orchestrates the supply-chain chat pipeline. **Business logic is unchanged**: intent runners (`run_shortlist`, `run_risk_explanation`, …), agents (`agents/searcher`, `evaluator`, `reporter`), and tools under `tools/` are the same; only **control flow** is expressed as a compiled `StateGraph`.

---

## Dependencies

- `langgraph` — `StateGraph`, `START` / `END`, conditional edges.
- `langchain-core` — shared types / stack alignment with the LangGraph ecosystem.

See `requirements.txt` in the project root.

---

## Where the graph lives (current layout)

| Item | Location |
|------|----------|
| **Intent runners & `parse_goal`** | `runners.py` (`run_shortlist`, `run_risk_explanation`, …, `_supplier_id_from_goal`) |
| **State schema** | `graph/state.py` — `OrchestratorState` |
| **Node callables** | `graph/nodes.py` — `node_check_goal`, `node_parse_prepare`, `node_clarify`, `node_execute`, `node_report`, plus `route_after_check`, `route_after_parse` |
| **Graph build** | `graph/workflow.py` — `build_workflow()` → `compile()`; singleton via `get_compiled_graph()` |
| **Public façade** | `orchestrator.py` — `run(goal)` calls `get_compiled_graph().invoke(...)`; also `get_supplier_explanation`, `chat_followup`, re-exports from `runners` |

The API (`api/main.py`) still calls `orchestrator.run` only; no change to HTTP contracts.

---

## State (`OrchestratorState`)

| Field | Role |
|-------|------|
| `goal` | User message (stripped by `run()` / `check_goal`). |
| `intent`, `slots` | From `parse_goal` (+ risk `supplier_id` fallback from goal text). |
| `trace` | **Append-only** list (LangGraph reducer `operator.add`): `parse` → (`clarify` **or** `execute` → `report`). |
| `data` | Structured payload for the Reporter or clarify branch. |
| `answer` | Final user-facing string. |
| `result_intent` | Intent after execution (matches legacy `result.get("intent", intent)`). |
| `_route_from_check`, `_route_from_parse` | Internal routing flags (empty goal → end; shortlist missing slots → clarify). |

---

## Nodes (same outcomes as pre-LangGraph `run()`)

| Node | Behavior |
|------|----------|
| **check_goal** | Empty goal → answer + empty trace/data/intent and exit. |
| **parse_prepare** | `parse_goal`; optional `supplier_id` extraction for risk; append `trace` parse step; route to **clarify** (shortlist without category/region) or **execute**. |
| **clarify** | Same clarification message and `data.clarify` as before; intent `clarify`; no Reporter. |
| **execute** | Dispatch to `run_shortlist` / `run_risk_explanation` / … / `run_supplier_tier`; append execute trace step. |
| **report** | On `data.error`, answer = error string; else `reporter.run(data, goal, intent)`; append report trace step. |

---

## Graph topology

```
START → check_goal ──(empty goal)──► END
           │
           └─(has goal)──► parse_prepare ──(clarify)──► END
                                    │
                                    └─(execute)──► execute → report → END
```

Conditional routing preserves:

- Early exit for empty goals.
- Shortlist clarification without hitting ML/agents.
- Normal path: parse → execute → report.

---

## Trace format

The merged `trace` list matches the previous implementation, e.g.:

- Success: `[{step: parse}, {step: execute, result_keys: [...]}, {step: report, done: true}]`
- Clarify: `[{step: parse}, {step: clarify}]`
- Empty goal: `[]`

---

## Optional future layout (larger codebase)

**Runners** are already in `runners.py`; **graph** is under `graph/`. To grow further, add helpers beside `graph/nodes.py` or split tools-only logic in `runners.py` without touching the StateGraph edges.

---

## Related docs

- `SCHEMA.md` — database schema.
- Root `PROJECT_DESCRIPTION.md` / `PROJECT_GUIDE.md` — full system architecture and run instructions.
