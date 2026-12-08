"""Safe rollback for scripts/migrate_add_evidence_metadata_columns.py.

Removes only the Phase E7.5.2.2 evidence metadata indexes and columns on `soil_tests`,
preserving all pre-existing tables, rows, verification statuses, and evidence references.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from sqlalchemy import create_engine, inspect, text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def rollback_migration(engine=None) -> None:
    if engine is None:
        from dotenv import load_dotenv

        load_dotenv()
        db_url = os.getenv("DATABASE_URL", "postgresql+psycopg2://soil:soil@localhost:5432/soildb")
        _connect_args = {"check_same_thread": False} if db_url.startswith("sqlite") else {}
        engine = create_engine(db_url, connect_args=_connect_args, pool_pre_ping=True)

    inspector = inspect(engine)
    if "soil_tests" not in set(inspector.get_table_names()):
        return

    with engine.begin() as conn:
        for idx_name in ("uq_soil_tests_evidence_sha256", "ix_soil_tests_evidence_sha256"):
            conn.execute(text(f"DROP INDEX IF EXISTS {idx_name}"))

        existing_cols = {c["name"] for c in inspector.get_columns("soil_tests")}
        for col_name in (
            "evidence_sha256",
            "evidence_content_type",
            "evidence_size_bytes",
            "evidence_submitted_by_farmer_id",
            "evidence_submitted_at",
        ):
            if col_name in existing_cols:
                conn.execute(text(f"ALTER TABLE soil_tests DROP COLUMN {col_name}"))


if __name__ == "__main__":
    rollback_migration()

