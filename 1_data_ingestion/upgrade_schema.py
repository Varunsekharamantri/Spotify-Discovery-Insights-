"""
upgrade_schema.py
─────────────────
Adds taxonomy classification columns to the `staged_documents` table in SQLite
so we can perform pre-computed quantitative queries.
"""

import sqlite3
import sys
from pathlib import Path

# Insert current directory to import config
sys.path.append(str(Path(__file__).resolve().parent))
from config import settings


def upgrade_db():
    db_path = Path(settings.database_path)
    if not db_path.exists():
        print(f"Error: Database file does not exist at: {db_path.resolve()}")
        sys.exit(1)

    print(f"Connecting to database at {db_path.resolve()}...")
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Get current columns
    cursor.execute("PRAGMA table_info(staged_documents)")
    columns = [row[1] for row in cursor.fetchall()]

    new_columns = {
        "theme": "TEXT",
        "frustration": "TEXT",
        "jtbd": "TEXT",
        "segment": "TEXT",
        "is_tagged": "INTEGER DEFAULT 0"
    }

    modified = False
    for col_name, col_type in new_columns.items():
        if col_name not in columns:
            print(f"Adding column '{col_name}' ({col_type})...")
            cursor.execute(f"ALTER TABLE staged_documents ADD COLUMN {col_name} {col_type}")
            modified = True
        else:
            print(f"Column '{col_name}' already exists.")

    if modified:
        # Create an index on is_tagged for fast retrieval of untagged rows
        try:
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_staged_docs_is_tagged ON staged_documents(is_tagged)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_staged_docs_theme ON staged_documents(theme)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_staged_docs_frustration ON staged_documents(frustration)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_staged_docs_segment ON staged_documents(segment)")
            print("Indices created successfully.")
        except Exception as e:
            print(f"Index creation warning/error: {e}")

        conn.commit()
        print("Database schema upgraded successfully!")
    else:
        print("Schema is already up to date. No changes made.")

    conn.close()


if __name__ == "__main__":
    upgrade_db()
