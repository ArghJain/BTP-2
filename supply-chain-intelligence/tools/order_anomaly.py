"""Order/behavior anomaly: detect anomalous order patterns. Python 3.11.2."""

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
        p = MODELS_DIR / "order_anomaly_model.pkl"
        if not p.exists():
            return None
        _model = joblib.load(p)
    return _model


def order_anomaly(supplier_id: int, last_n: int = 20) -> Optional[dict[str, Any]]:
    """Check if supplier's recent orders are anomalous. Returns is_anomaly, score."""
    m = _load()
    if m is None or not DB_PATH.exists():
        return None
    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.execute(
        "SELECT quantity FROM orders WHERE supplier_id = ? ORDER BY order_date DESC LIMIT ?",
        (supplier_id, last_n),
    )
    rows = cur.fetchall()
    conn.close()
    if not rows:
        return {"supplier_id": supplier_id, "is_anomaly": False, "message": "No orders found"}
    X = [[supplier_id, float(r[0])] for r in rows]
    scaler = m["scaler"]
    iso = m["model"]
    X_scaled = scaler.transform(X)
    pred = iso.predict(X_scaled)
    # -1 = anomaly, 1 = normal
    anomalies = (pred == -1).sum()
    return {
        "supplier_id": supplier_id,
        "is_anomaly": anomalies > len(pred) // 2,
        "anomaly_ratio": round(anomalies / len(pred), 2),
        "orders_checked": len(rows),
    }
