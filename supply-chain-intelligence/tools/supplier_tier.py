"""Supplier tier/segment: A/B/C from profile. Python 3.11.2."""

from pathlib import Path
from typing import Any, Optional

_path = Path(__file__).resolve().parent.parent
import sys
if str(_path) not in sys.path:
    sys.path.insert(0, str(_path))
from config import MODELS_DIR, FEATURE_NAMES

_model = None


def _load():
    global _model
    if _model is None:
        import joblib
        p = MODELS_DIR / "supplier_tier_model.pkl"
        if not p.exists():
            return None
        _model = joblib.load(p)
    return _model


def supplier_tier(supplier_id: Optional[int] = None, profile: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
    """Return tier A/B/C for supplier (by id from DB or from profile dict)."""
    m = _load()
    if m is None:
        return None
    if profile is None and supplier_id is not None:
        from tools.db import get_supplier_by_id
        s = get_supplier_by_id(supplier_id)
        profile = s.get("profile") if s else None
    if profile is None:
        return None
    X = [[float(profile.get(f, 0)) for f in FEATURE_NAMES]]
    scaler = m["scaler"]
    kmeans = m["model"]
    tier_map = m["tier_map"]
    X_scaled = scaler.transform(X)
    label = int(kmeans.predict(X_scaled)[0])
    tier = tier_map.get(label, "B")
    return {"supplier_id": supplier_id, "tier": tier, "cluster": label}
