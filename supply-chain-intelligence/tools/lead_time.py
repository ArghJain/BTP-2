"""Lead time predictor: expected days by supplier or category/region. Python 3.11.2."""

from pathlib import Path
from typing import Any, Optional

_path = Path(__file__).resolve().parent.parent
import sys
if str(_path) not in sys.path:
    sys.path.insert(0, str(_path))
from config import MODELS_DIR, DB_PATH

import sqlite3

_model = None


def _load():
    global _model
    if _model is None:
        import joblib
        p = MODELS_DIR / "lead_time_model.pkl"
        if not p.exists():
            return None
        _model = joblib.load(p)
    return _model


def lead_time_predict(supplier_id: Optional[int] = None, category: Optional[str] = None, region: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Predict lead time in days. Prefer supplier_id (from DB); else use category+region model."""
    if supplier_id is not None and DB_PATH.exists():
        conn = sqlite3.connect(str(DB_PATH))
        cur = conn.execute(
            'SELECT "avg_lead_time_days", category, region FROM suppliers WHERE supplier_id = ?',
            (supplier_id,),
        )
        row = cur.fetchone()
        conn.close()
        if row:
            return {"supplier_id": supplier_id, "lead_time_days": float(row[0]), "source": "profile"}
    m = _load()
    if m is None or (not category and not region):
        return None
    cat = category or "steel"
    reg = region or "Maharashtra"
    le_cat = m["le_cat"]
    le_reg = m["le_reg"]
    if cat not in le_cat.classes_:
        cat = le_cat.classes_[0]
    if reg not in le_reg.classes_:
        reg = le_reg.classes_[0]
    X = [[le_cat.transform([cat])[0], le_reg.transform([reg])[0]]]
    days = float(m["model"].predict(X)[0])
    return {"category": cat, "region": reg, "lead_time_days": max(1, round(days, 1)), "source": "model"}
