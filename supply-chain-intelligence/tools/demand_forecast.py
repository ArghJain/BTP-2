"""Demand forecast model: predict demand by category. Python 3.11.2."""

from pathlib import Path
from typing import Any, Optional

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
        p = MODELS_DIR / "demand_model.pkl"
        if not p.exists():
            return None
        _model = joblib.load(p)
    return _model


def demand_forecast(category: str, horizon_weeks: int = 2) -> Optional[dict[str, Any]]:
    """Return forecast for category: { mean, std, next_weeks: [float, ...] }. None if model missing."""
    m = _load()
    if m is None or category not in m:
        return None
    data = m.get(category, {})
    last = data.get("last_weeks", [100])
    mean = data.get("mean", 100)
    std = data.get("std", 10)
    trend = data.get("trend", 0)
    next_weeks = [mean + trend * (i + 1) for i in range(horizon_weeks)]
    return {"category": category, "mean": mean, "std": std, "next_weeks": next_weeks}
