"""Disruption/risk score by region and category. Python 3.11.2."""

from pathlib import Path
from typing import Any, Optional
import numpy as np

_path = Path(__file__).resolve().parent.parent
import sys
if str(_path) not in sys.path:
    sys.path.insert(0, str(_path))
from config import MODELS_DIR

_model = None


def _load():
    global _model
    if _model is None:
        import joblib
        p = MODELS_DIR / "risk_model.pkl"
        if not p.exists():
            return None
        _model = joblib.load(p)
    return _model


def risk_score(region: str, category: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Return risk score 0-1 for region (and optional category)."""
    m = _load()
    if m is None:
        return None
    risk_map = m.get("risk_map", {})
    if category:
        key = (region, category)
        score = risk_map.get(key, 0.5)
        level = "high" if score > 0.6 else "medium" if score > 0.4 else "low"
        return {"region": region, "category": category, "risk_score": round(score, 3), "risk_level": level}
    # No category: average over all categories for this region
    region_scores = [v for (r, c), v in risk_map.items() if r == region]
    score = float(np.mean(region_scores)) if region_scores else 0.5
    level = "high" if score > 0.6 else "medium" if score > 0.4 else "low"
    return {"region": region, "category": None, "risk_score": round(score, 3), "risk_level": level}
