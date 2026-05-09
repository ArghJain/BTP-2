"""
Train all 5 ML models: demand forecast, lead time, risk score, order anomaly, supplier tier.
Run after generate_data.py and generate_ml_data.py. Saves to models/.
Python 3.11.2 compatible.
"""

import sys
from pathlib import Path
import sqlite3
import numpy as np
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DB_PATH, MODELS_DIR, FEATURE_NAMES, CATEGORIES, REGIONS

from sklearn.linear_model import Ridge
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder

RANDOM_SEED = 42


def get_conn():
    return sqlite3.connect(str(DB_PATH))


def train_demand():
    """Demand forecast: by category, predict next week(s). Simple rolling mean + trend."""
    conn = get_conn()
    cur = conn.execute(
        "SELECT category, week_id, demand_quantity FROM demand_history ORDER BY category, week_id"
    )
    rows = cur.fetchall()
    conn.close()
    by_cat = {}
    for (cat, week, qty) in rows:
        by_cat.setdefault(cat, []).append((week, qty))
    # Store last 12 weeks per category and mean/std for simple forecast
    model = {}
    for cat in CATEGORIES:
        data = by_cat.get(cat, [(0, 100)])
        weeks = [x[0] for x in data]
        qtys = [x[1] for x in data]
        model[cat] = {
            "last_weeks": qtys[-12:],
            "mean": float(np.mean(qtys)),
            "std": float(np.std(qtys)) or 1.0,
            "trend": float(np.polyfit(weeks, qtys, 1)[0]) if len(weeks) > 1 else 0.0,
        }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / "demand_model.pkl")
    print("  demand_model.pkl")
    return model


def train_lead_time():
    """Lead time: predict days from supplier category/region. Use DB avg_lead_time_days as base."""
    conn = get_conn()
    cur = conn.execute(
        'SELECT supplier_id, category, region, "avg_lead_time_days" FROM suppliers'
    )
    rows = cur.fetchall()
    conn.close()
    X_cat = [r[1] for r in rows]
    X_reg = [r[2] for r in rows]
    y = [float(r[3]) for r in rows]
    le_cat = LabelEncoder()
    le_reg = LabelEncoder()
    X_cat_enc = le_cat.fit_transform(X_cat)
    X_reg_enc = le_reg.fit_transform(X_reg)
    X = np.column_stack([X_cat_enc, X_reg_enc])
    reg = Ridge(alpha=1.0, random_state=RANDOM_SEED).fit(X, y)
    joblib.dump(
        {"model": reg, "le_cat": le_cat, "le_reg": le_reg, "categories": CATEGORIES, "regions": REGIONS},
        MODELS_DIR / "lead_time_model.pkl",
    )
    print("  lead_time_model.pkl")
    return reg


def train_risk():
    """Risk score: region + category -> 0-1. RandomForest on synthetic risk labels."""
    rng = np.random.default_rng(RANDOM_SEED)
    conn = get_conn()
    cur = conn.execute("SELECT supplier_id, category, region FROM suppliers")
    rows = cur.fetchall()
    conn.close()
    # Synthetic risk: higher for some regions/categories
    risk_map = {}
    for r in REGIONS:
        for c in CATEGORIES:
            risk_map[(r, c)] = float(rng.uniform(0.2, 0.9))
    X_cat = [r[1] for r in rows]
    X_reg = [r[2] for r in rows]
    y = [risk_map[(r[2], r[1])] for r in rows]
    le_cat = LabelEncoder()
    le_reg = LabelEncoder()
    X = np.column_stack([
        le_cat.fit_transform(X_cat),
        le_reg.fit_transform(X_reg),
    ])
    reg = Ridge(alpha=1.0, random_state=RANDOM_SEED).fit(X, y)
    joblib.dump(
        {"model": reg, "le_cat": le_cat, "le_reg": le_reg, "risk_map": risk_map},
        MODELS_DIR / "risk_model.pkl",
    )
    print("  risk_model.pkl")
    return reg


def train_order_anomaly():
    """Order anomaly: per-supplier quantity stats + Isolation Forest on (supplier_id, quantity)."""
    conn = get_conn()
    cur = conn.execute("SELECT supplier_id, quantity FROM orders")
    rows = cur.fetchall()
    conn.close()
    X = np.array([[r[0], float(r[1])] for r in rows])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    iso = IsolationForest(contamination=0.05, random_state=RANDOM_SEED).fit(X_scaled)
    joblib.dump(
        {"model": iso, "scaler": scaler},
        MODELS_DIR / "order_anomaly_model.pkl",
    )
    print("  order_anomaly_model.pkl")
    return iso


def train_supplier_tier():
    """Supplier tier: KMeans(3) on supplier features -> A/B/C by mean trust."""
    conn = get_conn()
    cur = conn.execute(
        "SELECT supplier_id, " + ", ".join(f'"{f}"' for f in FEATURE_NAMES) + " FROM suppliers"
    )
    rows = cur.fetchall()
    conn.close()
    X = np.array([[float(r[i]) for i in range(1, len(FEATURE_NAMES) + 1)] for r in rows])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    kmeans = KMeans(n_clusters=3, random_state=RANDOM_SEED, n_init=10).fit(X_scaled)
    # Label clusters: 0=low, 1=mid, 2=high by mean of first few "quality" features
    order_idx = np.argsort(kmeans.cluster_centers_.mean(axis=1))
    tier_map = {order_idx[0]: "C", order_idx[1]: "B", order_idx[2]: "A"}
    joblib.dump(
        {"model": kmeans, "scaler": scaler, "tier_map": tier_map, "feature_names": FEATURE_NAMES},
        MODELS_DIR / "supplier_tier_model.pkl",
    )
    print("  supplier_tier_model.pkl")
    return kmeans


def main():
    if not DB_PATH.exists():
        print("Run data/generate_data.py and data/generate_ml_data.py first.")
        return
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print("Training ML models...")
    train_demand()
    train_lead_time()
    train_risk()
    train_order_anomaly()
    train_supplier_tier()
    print("Done. Models saved to", MODELS_DIR)


if __name__ == "__main__":
    main()
