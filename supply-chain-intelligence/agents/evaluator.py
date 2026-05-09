"""
Evaluator agent: call Trust API (batch when possible) for trust + anomaly; filter and rank.
Python 3.11.2 compatible.
"""

from typing import Any, Optional

from tools.trust_api import predict, anomaly, predict_batch, anomaly_batch


def run(suppliers: list[dict[str, Any]], min_trust: float = 0.0, exclude_anomaly: bool = True) -> list[dict[str, Any]]:
    """
    For each supplier, get trust score and anomaly; attach to record.
    Uses batch endpoints when multiple suppliers (fast); falls back to single calls for one supplier.
    """
    if not suppliers:
        return []

    profiles = [s.get("profile") or {} for s in suppliers]
    single_pred = None  # used only for single-supplier explanation

    # Prefer batch API (no SHAP) for speed when we have multiple suppliers
    if len(profiles) > 1:
        batch_scores = predict_batch(profiles)
        batch_anom = anomaly_batch(profiles)
        scores = batch_scores.get("scores", []) if batch_scores else []
        anom_results = batch_anom.get("results", []) if batch_anom else []
        while len(scores) < len(suppliers):
            scores.append(0.0)
        while len(anom_results) < len(suppliers):
            anom_results.append({"is_anomaly": True})
    else:
        single_pred = predict(profiles[0])
        anom = anomaly(profiles[0])
        scores = [single_pred.get("trust_score", 0.0) if single_pred else 0.0]
        anom_results = [anom if anom else {"is_anomaly": True}]

    results = []
    for i, s in enumerate(suppliers):
        trust_score = scores[i] if i < len(scores) else 0.0
        a = anom_results[i] if i < len(anom_results) else {}
        is_anomaly = a.get("is_anomaly", True)
        expl = (single_pred.get("explanation") or {}) if single_pred and i == 0 else {}
        summary = expl.get("summary") or ""
        strengths = expl.get("strengths") or []
        weaknesses = expl.get("weaknesses") or []
        results.append({
            "supplier_id": s.get("supplier_id"),
            "name": s.get("name"),
            "category": s.get("category"),
            "region": s.get("region"),
            "profile": profiles[i],
            "trust_score": trust_score,
            "is_anomaly": is_anomaly,
            "explanation_summary": summary,
            "strengths": strengths,
            "weaknesses": weaknesses,
        })

    filtered = [r for r in results if r["trust_score"] >= min_trust]
    if exclude_anomaly:
        filtered = [r for r in filtered if not r["is_anomaly"]]
    filtered.sort(key=lambda x: x["trust_score"], reverse=True)
    return filtered
