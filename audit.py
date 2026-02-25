import argparse
import csv
import os
import sqlite3
from typing import List, Tuple

DEFAULT_DB = os.getenv("APPOINTMENTS_DB", "appointments.db")


def fetch_audit_rows(db_path: str) -> Tuple[List[str], List[sqlite3.Row]]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT * FROM audit_log ORDER BY created_at").fetchall()
        columns = rows[0].keys() if rows else []
        return list(columns), rows
    finally:
        conn.close()


def export_csv(db_path: str, output_path: str) -> int:
    columns, rows = fetch_audit_rows(db_path)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if columns:
            writer.writerow(columns)
            for row in rows:
                writer.writerow([row[col] for col in columns])
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export audit_log to CSV")
    parser.add_argument("--db", default=DEFAULT_DB, help="Path to appointments.db")
    parser.add_argument("--out", default="audit_log.csv", help="Output CSV path")
    args = parser.parse_args()

    if not os.path.exists(args.db):
        raise SystemExit(f"Database not found: {args.db}")

    count = export_csv(args.db, args.out)
    print(f"Exported {count} audit rows to {args.out}")


if __name__ == "__main__":
    main()
