"""
Generate synthetic data for ML models: demand history, orders.
Run after generate_data.py (suppliers.db must exist).
Python 3.11.2 compatible.
"""

import sqlite3
import sys
from pathlib import Path
from datetime import datetime, timedelta

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DB_PATH, DATA_DIR, CATEGORIES, REGIONS

import numpy as np

RANDOM_SEED = 42
N_WEEKS = 52
ORDERS_PER_SUPPLIER_AVG = 30


def main():
    if not DB_PATH.exists():
        print("Run data/generate_data.py first to create suppliers.db")
        return
    rng = np.random.default_rng(RANDOM_SEED)
    conn = sqlite3.connect(str(DB_PATH))

    # Demand history: (category, week_id, demand_quantity) - weekly demand per category
    conn.execute("""
        CREATE TABLE IF NOT EXISTS demand_history (
            category TEXT,
            week_id INTEGER,
            demand_quantity REAL,
            PRIMARY KEY (category, week_id)
        )
    """)
    conn.execute("DELETE FROM demand_history")
    for cat in CATEGORIES:
        base = 100 + rng.integers(0, 200)
        trend = rng.normal(0, 2, N_WEEKS).cumsum()
        for w in range(N_WEEKS):
            qty = max(10, base + trend[w] + rng.normal(0, 15))
            conn.execute(
                "INSERT INTO demand_history (category, week_id, demand_quantity) VALUES (?, ?, ?)",
                (cat, w, float(qty)),
            )

    # Orders: (order_id, supplier_id, category, quantity, order_date)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS orders (
            order_id INTEGER PRIMARY KEY,
            supplier_id INTEGER,
            category TEXT,
            quantity REAL,
            order_date TEXT
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_orders_supplier ON orders(supplier_id)")
    conn.execute("DELETE FROM orders")
    cur = conn.execute("SELECT supplier_id, category FROM suppliers")
    rows = cur.fetchall()
    order_id = 1
    base_date = datetime(2024, 1, 1)
    for (supplier_id, category) in rows:
        n_orders = rng.poisson(ORDERS_PER_SUPPLIER_AVG)
        for _ in range(n_orders):
            days_ago = int(rng.integers(0, 365))
            qty = float(rng.uniform(5, 500))
            d = (base_date + timedelta(days=days_ago)).strftime("%Y-%m-%d")
            conn.execute(
                "INSERT INTO orders (order_id, supplier_id, category, quantity, order_date) VALUES (?, ?, ?, ?, ?)",
                (order_id, supplier_id, category, qty, d),
            )
            order_id += 1

    conn.commit()
    conn.close()
    print(f"Created demand_history ({len(CATEGORIES)} x {N_WEEKS} rows) and orders ({order_id - 1} rows) in {DB_PATH}")


if __name__ == "__main__":
    main()
