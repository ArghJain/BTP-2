"""
SQLite access for suppliers. Python 3.11.2 compatible.
"""

import sqlite3
from pathlib import Path
from typing import Any, Optional

# Resolve path relative to project root
_here = Path(__file__).resolve().parent.parent
from config import DB_PATH, FEATURE_NAMES


def get_connection() -> sqlite3.Connection:
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found at {DB_PATH}. Run: python data/generate_data.py"
        )
    return sqlite3.connect(str(DB_PATH))


def search_suppliers(
    category: Optional[str] = None,
    region: Optional[str] = None,
    name_contains: Optional[str] = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Return list of suppliers with full profiles (id, name, category, region + 40 features)."""
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    query = "SELECT * FROM suppliers WHERE 1=1"
    params: list[Any] = []
    if category:
        query += " AND category = ?"
        params.append(category.lower())
    if region and str(region).strip().lower() != "india":
        query += " AND LOWER(region) = ?"
        params.append(str(region).strip().lower())
    if name_contains and str(name_contains).strip():
        query += " AND LOWER(name) LIKE ?"
        params.append("%" + str(name_contains).strip().lower() + "%")
    query += " ORDER BY supplier_id LIMIT ?"
    params.append(limit)
    cur.execute(query, params)
    rows = cur.fetchall()
    conn.close()
    result = []
    for row in rows:
        d = dict(row)
        # Build profile dict for trust API (only the 40 features)
        profile = {f: d[f] for f in FEATURE_NAMES if f in d}
        result.append({
            "supplier_id": d["supplier_id"],
            "name": d["name"],
            "category": d["category"],
            "region": d["region"],
            "profile": profile,
        })
    return result


def _default_profile() -> dict[str, Any]:
    """Return a default profile (40 features) for new suppliers. Uses mid-range values."""
    import random
    rng = random.Random(42)
    return {
        "revenue_m": 100.0,
        "profit_margin": 15.0,
        "operational_eff": 0.75,
        "compliance_score": 75.0,
        "cust_rating": 3.5,
        "cust_feedback_count": 80,
        "sustainability_idx": 0.5,
        "innovation_idx": 0.5,
        "delivery_timeliness": 0.85,
        "after_sales": 3.0,
        "debt_to_equity": 1.0,
        "roa": 10.0,
        "defect_rate": 0.02,
        "capacity_util": 0.8,
        "on_time_delivery": 0.85,
        "warranty_claim_rate": 0.05,
        "reg_violation_count": 0,
        "certifications_count": 2,
        "market_share": 0.1,
        "employee_count": 500,
        "training_hours_per_emp": 20.0,
        "it_system_maturity": 0.6,
        "supplier_diversity": 0.5,
        "supply_chain_resilience": 0.6,
        "carbon_intensity": 0.5,
        "renewable_energy_ratio": 0.3,
        "region_risk_index": 0.4,
        "currency_volatility": 0.3,
        "avg_lead_time_days": 15.0,
        "expedite_ratio": 0.1,
        "it_incident_rate": 0.05,
        "data_quality_score": 0.8,
        "contract_breach_count": 0,
        "legal_dispute_count": 0,
        "brand_reputation": 0.6,
        "partnership_years": 5,
        "mgmt_stability_index": 0.7,
        "innovation_pipeline_strength": 0.5,
        "cybersecurity_maturity": 0.6,
        "digitization_level": 0.5,
    }


def add_supplier(
    name: str,
    category: str,
    region: str,
    profile: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Insert a new supplier. If profile is None, use default feature values.
    Returns the new supplier dict (supplier_id, name, category, region, profile).
    """
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT COALESCE(MAX(supplier_id), 0) + 1 FROM suppliers")
    new_id = cur.fetchone()[0]
    prof = profile if isinstance(profile, dict) else _default_profile()
    # Ensure all FEATURE_NAMES present
    for f in FEATURE_NAMES:
        if f not in prof:
            prof[f] = _default_profile().get(f, 0.0)
    values = [new_id, (name or "").strip() or f"Supplier_{new_id}", (category or "steel").lower(), (region or "Maharashtra").strip()]
    values += [float(prof.get(f, 0.0)) for f in FEATURE_NAMES]
    placeholders = ", ".join(["?"] * (4 + len(FEATURE_NAMES)))
    feat_cols = ", ".join(f'"{f}"' for f in FEATURE_NAMES)
    cur.execute(
        "INSERT INTO suppliers (supplier_id, name, category, region, " + feat_cols + ") VALUES (" + placeholders + ")",
        values,
    )
    conn.commit()
    conn.close()
    return {
        "supplier_id": new_id,
        "name": values[1],
        "category": values[2],
        "region": values[3],
        "profile": {f: prof[f] for f in FEATURE_NAMES},
    }


def get_supplier_by_id(supplier_id: int) -> Optional[dict[str, Any]]:
    """Get one supplier by id."""
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("SELECT * FROM suppliers WHERE supplier_id = ?", (supplier_id,))
    row = cur.fetchone()
    conn.close()
    if row is None:
        return None
    d = dict(row)
    profile = {f: d[f] for f in FEATURE_NAMES if f in d}
    return {
        "supplier_id": d["supplier_id"],
        "name": d["name"],
        "category": d["category"],
        "region": d["region"],
        "profile": profile,
    }
