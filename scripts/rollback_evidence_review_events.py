"""Safe rollback for scripts/migrate_add_evidence_review_events.py.

Drops only the `evidence_review_events` table and its indexes, preserving all
pre-existing tables, rows, verification statuses, and evidence references.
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
    if "evidence_review_events" not in set(inspector.get_table_names()):
        return

    with engine.begin() as conn:
        for idx_name in (
            "ix_evidence_review_events_soil_test_id",
            "ix_evidence_review_events_reviewer_id",
        ):
            conn.execute(text(f"DROP INDEX IF EXISTS {idx_name}"))
        conn.execute(text("DROP TABLE IF EXISTS evidence_review_events"))


if __name__ == "__main__":
    rollback_migration()

