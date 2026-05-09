"""
Export a sample of suppliers from suppliers.db to CSV for use as external-data template.
Run after generate_data.py. Output: data/sample_suppliers.csv
Python 3.11.2 compatible.
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DB_PATH, FEATURE_NAMES

SAMPLE_SIZE = 50
OUTPUT_CSV = Path(__file__).resolve().parent / "sample_suppliers.csv"


def main():
    if not DB_PATH.exists():
        print("Run generate_data.py first to create", DB_PATH)
        return
    import sqlite3
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    cur = conn.execute(
        "SELECT supplier_id, name, category, region, " + ", ".join(f'"{f}"' for f in FEATURE_NAMES) + " FROM suppliers LIMIT ?",
        (SAMPLE_SIZE,),
    )
    rows = cur.fetchall()
    conn.close()
    if not rows:
        print("No rows in suppliers table.")
        return
    headers = ["supplier_id", "name", "category", "region"] + FEATURE_NAMES
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=headers, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(dict(row))
    print(f"Exported {len(rows)} suppliers to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
