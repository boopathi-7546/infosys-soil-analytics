"""Safe, idempotent additive migration for Phase E7.5.3 `evidence_review_events` table.

Preserves all existing tables, rows, verification statuses, and evidence references.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from sqlalchemy import create_engine, text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.database import Base
from app.models import EvidenceReviewEvent  # noqa: F401


def run_migration(engine=None) -> None:
    if engine is None:
        from dotenv import load_dotenv

        load_dotenv()
        db_url = os.getenv("DATABASE_URL", "postgresql+psycopg2://soil:soil@localhost:5432/soildb")
        _connect_args = {"check_same_thread": False} if db_url.startswith("sqlite") else {}
        engine = create_engine(db_url, connect_args=_connect_args, pool_pre_ping=True)

    Base.metadata.create_all(engine, tables=[EvidenceReviewEvent.__table__])
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_evidence_review_events_soil_test_id "
                "ON evidence_review_events (soil_test_id)"
            )
        )
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_evidence_review_events_reviewer_id "
                "ON evidence_review_events (reviewer_id)"
            )
        )


if __name__ == "__main__":
    run_migration()

