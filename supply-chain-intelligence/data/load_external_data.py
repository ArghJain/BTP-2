"""
Load supplier data from an external CSV into suppliers.db.
Schema must match docs/SCHEMA.md (supplier_id, name, category, region + 40 feature columns).
Usage: python data/load_external_data.py <path_to.csv> [--replace]
  --replace: clear existing suppliers before loading (default: append/update by supplier_id).
Python 3.11.2 compatible.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DB_PATH, FEATURE_NAMES, CATEGORIES, REGIONS


def normalize_region(r: str) -> str:
    s = (r or "").strip()
    for reg in REGIONS:
        if reg.lower() == s.lower():
            return reg
    return s


def normalize_category(c: str) -> str:
    s = (c or "").strip().lower()
    for cat in CATEGORIES:
        if cat == s:
            return cat
    return s


def main():
    parser = argparse.ArgumentParser(description="Load supplier CSV into suppliers.db")
    parser.add_argument("csv_path", type=Path, help="Path to CSV file")
    parser.add_argument("--replace", action="store_true", help="Clear suppliers table before loading")
    args = parser.parse_args()
    csv_path = args.csv_path.resolve()
    if not csv_path.exists():
        print("File not found:", csv_path)
        return
    if not DB_PATH.exists():
        print("Database not found. Run generate_data.py first.")
        return

    import sqlite3
    conn = sqlite3.connect(str(DB_PATH))
    if args.replace:
        conn.execute("DELETE FROM suppliers")
        conn.commit()
        print("Cleared suppliers table.")

    required = {"supplier_id", "name", "category", "region"}
    feature_set = set(FEATURE_NAMES)
    all_cols = ["supplier_id", "name", "category", "region"] + FEATURE_NAMES

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            print("CSV has no header.")
            conn.close()
            return
        headers = [h.strip() for h in reader.fieldnames]
        missing = required - set(headers)
        if missing:
            print("CSV missing columns:", missing)
            conn.close()
            return
        # Map header to our column names (case-insensitive for optional features)
        header_map = {}
        for h in headers:
            if h in required or h in feature_set:
                header_map[h] = h
            elif h.lower() in [x.lower() for x in FEATURE_NAMES]:
                for fn in FEATURE_NAMES:
                    if fn.lower() == h.lower():
                        header_map[h] = fn
                        break

        inserted = 0
        updated = 0
        for row in reader:
            sid = row.get("supplier_id", "").strip()
            if not sid:
                continue
            try:
                supplier_id = int(sid)
            except ValueError:
                continue
            name = (row.get("name") or "").strip() or f"Supplier_{supplier_id}"
            category = normalize_category(row.get("category") or "steel")
            region = normalize_region(row.get("region") or "Maharashtra")
            values = [supplier_id, name, category, region]
            for f in FEATURE_NAMES:
                v = row.get(header_map.get(f, f), row.get(f, 0))
                try:
                    values.append(float(v) if v != "" else 0.0)
                except (TypeError, ValueError):
                    values.append(0.0)

            placeholders = ", ".join(["?"] * len(all_cols))
            cols = "supplier_id, name, category, region, " + ", ".join(f'"{f}"' for f in FEATURE_NAMES)
            conn.execute(
                "INSERT OR REPLACE INTO suppliers (" + cols + ") VALUES (" + placeholders + ")",
                values,
            )
            inserted += 1

    conn.commit()
    conn.close()
    print(f"Loaded {inserted} rows from {csv_path} into {DB_PATH}")


if __name__ == "__main__":
    main()
