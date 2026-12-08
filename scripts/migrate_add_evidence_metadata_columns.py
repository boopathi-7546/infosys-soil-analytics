"""Safe, idempotent additive migration for Phase E7.5.2.2 evidence metadata columns.

Adds to `soil_tests`:
- `evidence_sha256` (VARCHAR(64), nullable)
- `evidence_content_type` (VARCHAR(64), nullable)
- `evidence_size_bytes` (INTEGER, nullable)
- `evidence_submitted_by_farmer_id` (INTEGER REFERENCES farmers(id) ON DELETE SET NULL, nullable)
- `evidence_submitted_at` (TIMESTAMP WITH TIME ZONE / DATETIME, nullable)

Adds indexes:
- `ix_soil_tests_evidence_sha256`
- `uq_soil_tests_evidence_sha256` (partial unique index WHERE evidence_sha256 IS NOT NULL)

Preserves all existing records, verification statuses, and evidence references.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from sqlalchemy import create_engine, inspect, text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _add_columns_if_missing(engine, table_name: str, columns: list[tuple[str, str, str]]) -> None:
    """columns: list of (col_name, pg_ddl, sqlite_ddl)."""
    inspector = inspect(engine)
    if table_name not in inspector.get_table_names():
        return
    is_sqlite = engine.url.drivername.startswith("sqlite")
    existing = {c["name"] for c in inspector.get_columns(table_name)}
    with engine.begin() as conn:
        for col_name, pg_ddl, sqlite_ddl in columns:
            if col_name not in existing:
                ddl = sqlite_ddl if is_sqlite else pg_ddl
                conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {ddl}"))


def run_migration(engine=None) -> None:
    if engine is None:
        from dotenv import load_dotenv

        load_dotenv()
        db_url = os.getenv("DATABASE_URL", "postgresql+psycopg2://soil:soil@localhost:5432/soildb")
        _connect_args = {"check_same_thread": False} if db_url.startswith("sqlite") else {}
        engine = create_engine(db_url, connect_args=_connect_args, pool_pre_ping=True)

    _add_columns_if_missing(
        engine,
        "soil_tests",
        [
            ("evidence_sha256", "VARCHAR(64)", "VARCHAR(64)"),
            ("evidence_content_type", "VARCHAR(64)", "VARCHAR(64)"),
            ("evidence_size_bytes", "INTEGER", "INTEGER"),
            (
                "evidence_submitted_by_farmer_id",
                "INTEGER REFERENCES farmers(id) ON DELETE SET NULL",
                "INTEGER REFERENCES farmers(id) ON DELETE SET NULL",
            ),
            ("evidence_submitted_at", "TIMESTAMP WITH TIME ZONE", "DATETIME"),
        ],
    )

    with engine.begin() as conn:
        conn.execute(
            text("CREATE INDEX IF NOT EXISTS ix_soil_tests_evidence_sha256 ON soil_tests (evidence_sha256)")
        )
        dup_sha = conn.execute(
            text(
                "SELECT evidence_sha256, COUNT(*) FROM soil_tests "
                "WHERE evidence_sha256 IS NOT NULL GROUP BY evidence_sha256 HAVING COUNT(*) > 1"
            )
        ).fetchall()
        if dup_sha:
            raise RuntimeError(
                f"Cannot create uq_soil_tests_evidence_sha256: duplicate non-null values found: {dup_sha}"
            )
        conn.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_soil_tests_evidence_sha256 "
                "ON soil_tests (evidence_sha256) WHERE evidence_sha256 IS NOT NULL"
            )
        )


if __name__ == "__main__":
    run_migration()

