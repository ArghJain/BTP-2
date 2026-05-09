"""
Client for the Trust Score API (your existing btp shap backend).
Python 3.11.2 compatible.
"""

import requests
from typing import Any, Optional

from config import TRUST_API_URL, TRUST_API_TIMEOUT


def predict(profile: dict[str, Any]) -> Optional[dict[str, Any]]:
    """POST /predict with profile; returns trust_score, local_shap, explanation."""
    try:
        r = requests.post(
            f"{TRUST_API_URL}/predict",
            json=profile,
            timeout=TRUST_API_TIMEOUT,
        )
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def anomaly(profile: dict[str, Any]) -> Optional[dict[str, Any]]:
    """POST /anomaly; returns reconstruction_error, threshold, is_anomaly."""
    try:
        r = requests.post(
            f"{TRUST_API_URL}/anomaly",
            json=profile,
            timeout=TRUST_API_TIMEOUT,
        )
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def predict_batch(profiles: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """POST /predict_batch (no SHAP); returns {scores: [float, ...]}."""
    if not profiles:
        return {"scores": []}
    try:
        r = requests.post(
            f"{TRUST_API_URL}/predict_batch",
            json={"profiles": profiles},
            timeout=max(TRUST_API_TIMEOUT, 15 + len(profiles)),
        )
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def anomaly_batch(profiles: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """POST /anomaly_batch; returns {results: [{reconstruction_error, threshold, is_anomaly}, ...]}."""
    if not profiles:
        return {"results": []}
    try:
        r = requests.post(
            f"{TRUST_API_URL}/anomaly_batch",
            json={"profiles": profiles},
            timeout=max(TRUST_API_TIMEOUT, 10 + len(profiles)),
        )
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def recommend(profile: dict[str, Any]) -> Optional[dict[str, Any]]:
    """POST /recommend; returns neighbors."""
    try:
        r = requests.post(
            f"{TRUST_API_URL}/recommend",
            json=profile,
            timeout=TRUST_API_TIMEOUT,
        )
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def health() -> bool:
    """GET /health."""
    try:
        r = requests.get(f"{TRUST_API_URL}/health", timeout=5)
        return r.status_code == 200
    except Exception:
        return False
