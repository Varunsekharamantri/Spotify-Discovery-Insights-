"""
Export the scraped review corpus (staging.db) to a human-readable CSV so the
jury / reviewers can inspect exactly what was scraped and how it was categorized.

Usage:
    python export_csv.py

Output: data/scraped_reviews.csv  (one row per review, 4,225 reviews)
"""
from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

HERE = Path(__file__).resolve().parent
DB_PATH = HERE / "data" / "staging.db"
CSV_PATH = HERE / "data" / "scraped_reviews.csv"

# Reviewer-friendly columns: the raw scrape (source, author, text, …) plus the
# AI categorization (sentiment, theme, frustration, jtbd, segment).
COLUMNS = [
    "id", "source", "author", "timestamp", "title", "text",
    "sentiment", "language", "theme", "frustration", "jtbd", "segment", "url",
]


def main() -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        f"SELECT {', '.join(COLUMNS)} FROM staged_documents ORDER BY source, id"
    ).fetchall()
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for r in rows:
            writer.writerow([r[c] for c in COLUMNS])
    print(f"Wrote {len(rows)} rows to {CSV_PATH}")


if __name__ == "__main__":
    main()
