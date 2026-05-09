"""
Generate supplier dataset for Supply Chain Intelligence Platform.
Creates SQLite DB with suppliers (40-feature profiles + category, region).
Compatible with Python 3.11.2.
"""

import sqlite3
import sys
from pathlib import Path

# Add parent so we can import config
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from config import FEATURE_NAMES, CATEGORIES, REGIONS, DB_PATH, DATA_DIR

RANDOM_SEED = 42
N_SUPPLIERS = 600


def generate_profiles(n: int):
    """Generate n supplier profiles (dicts with FEATURE_NAMES keys)."""
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for _ in range(n):
        row = {
            "revenue_m": float(rng.normal(100, 25)),
            "profit_margin": float(rng.uniform(2, 40)),
            "operational_eff": float(rng.uniform(0.5, 1.0)),
            "compliance_score": float(rng.uniform(50, 100)),
            "cust_rating": float(rng.uniform(1, 5)),
            "cust_feedback_count": int(rng.poisson(80)),
            "sustainability_idx": float(rng.uniform(0, 1)),
            "innovation_idx": float(rng.uniform(0, 1)),
            "delivery_timeliness": float(rng.uniform(0.7, 1.0)),
            "after_sales": float(rng.uniform(1, 5)),
            "debt_to_equity": float(rng.uniform(0, 3)),
            "roa": float(rng.uniform(-5, 25)),
            "defect_rate": float(rng.uniform(0, 0.1)),
            "capacity_util": float(rng.uniform(0.6, 1.0)),
            "on_time_delivery": float(rng.uniform(0.6, 1.0)),
            "warranty_claim_rate": float(rng.uniform(0, 0.2)),
            "reg_violation_count": int(rng.poisson(1)),
            "certifications_count": int(rng.integers(0, 6)),
            "market_share": float(rng.uniform(0, 0.3)),
            "employee_count": int(rng.integers(50, 5000)),
            "training_hours_per_emp": float(rng.uniform(1, 40)),
            "it_system_maturity": float(rng.uniform(0, 1)),
            "supplier_diversity": float(rng.uniform(0, 1)),
            "supply_chain_resilience": float(rng.uniform(0, 1)),
            "carbon_intensity": float(rng.uniform(0.1, 1.5)),
            "renewable_energy_ratio": float(rng.uniform(0, 1)),
            "region_risk_index": float(rng.uniform(0, 1)),
            "currency_volatility": float(rng.uniform(0, 1)),
            "avg_lead_time_days": float(rng.uniform(3, 60)),
            "expedite_ratio": float(rng.uniform(0, 0.3)),
            "it_incident_rate": float(rng.uniform(0, 0.2)),
            "data_quality_score": float(rng.uniform(0, 1)),
            "contract_breach_count": int(rng.poisson(1)),
            "legal_dispute_count": int(rng.poisson(1)),
            "brand_reputation": float(rng.uniform(0, 1)),
            "partnership_years": int(rng.integers(0, 30)),
            "mgmt_stability_index": float(rng.uniform(0, 1)),
            "innovation_pipeline_strength": float(rng.uniform(0, 1)),
            "cybersecurity_maturity": float(rng.uniform(0, 1)),
            "digitization_level": float(rng.uniform(0, 1)),
        }
        rows.append(row)
    return rows


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()

    profiles = generate_profiles(N_SUPPLIERS)
    rng = np.random.default_rng(RANDOM_SEED)
    categories = list(rng.choice(CATEGORIES, N_SUPPLIERS))
    regions = list(rng.choice(REGIONS, N_SUPPLIERS))

    conn = sqlite3.connect(str(DB_PATH))
    # Table: supplier_id, name, category, region + one column per feature (real or integer)
    cols = ["supplier_id INTEGER PRIMARY KEY", "name TEXT", "category TEXT", "region TEXT"]
    for f in FEATURE_NAMES:
        cols.append(f'"{f}" REAL')
    conn.execute(
        "CREATE TABLE suppliers (" + ", ".join(cols) + ")"
    )
    conn.execute(
        "CREATE INDEX idx_category ON suppliers(category)"
    )
    conn.execute(
        "CREATE INDEX idx_region ON suppliers(region)"
    )

    for i, (prof, cat, reg) in enumerate(zip(profiles, categories, regions)):
        # India-themed supplier names: category and state
        reg_slug = reg.replace(" ", "_")
        name = f"Supplier_{i+1}_{cat}_{reg_slug}_IN"
        placeholders = ", ".join(["?"] * (4 + len(FEATURE_NAMES)))
        values = [i + 1, name, cat, reg] + [prof[f] for f in FEATURE_NAMES]
        feat_cols = ", ".join(f'"{f}"' for f in FEATURE_NAMES)
        conn.execute(
            "INSERT INTO suppliers (supplier_id, name, category, region, " + feat_cols + ") VALUES (" + placeholders + ")",
            values,
        )
    conn.commit()
    conn.close()
    print(f"Created {DB_PATH} with {N_SUPPLIERS} suppliers.")


if __name__ == "__main__":
    main()
