"""Safe rollback for scripts/migrate_add_sample_identity_and_evidence.py.

Removes only the additive indexes, columns, and `soil_samples` table introduced
by Phase E7.3, preserving all pre-existing tables and rows.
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
    existing_tables = set(inspector.get_table_names())

    with engine.begin() as conn:
        for idx_name in (
            "uq_soil_tests_primary_sample",
            "uq_soil_images_sha256",
            "ix_fields_farm_id",
            "ix_soil_images_soil_sample_id",
            "ix_soil_images_image_sha256",
            "ix_soil_images_image_dhash",
            "ix_soil_tests_soil_sample_id",
            "ix_soil_tests_evidence_review_status",
        ):
            conn.execute(text(f"DROP INDEX IF EXISTS {idx_name}"))

        drops = {
            "soil_tests": [
                "soil_sample_id", "is_qc_duplicate", "organic_carbon",
                "n_method", "p_method", "k_method", "ph_method", "oc_method", "moisture_method",
                "lab_report_id", "lab_evidence_ref", "laboratory_name",
                "evidence_review_status", "evidence_reviewer_id", "evidence_review_date",
                "rejection_reason",
            ],
            "soil_images": [
                "soil_sample_id", "photo_capture_stage", "image_sha256", "image_dhash",
                "camera_device", "lighting_condition", "color_card_present", "scale_ref_present",
            ],
            "fields": ["farm_id", "village", "district", "state", "latitude", "longitude"],
            "farmers": ["is_reviewer"],
        }
        for tbl, cols in drops.items():
            if tbl not in existing_tables:
                continue
            tbl_cols = {c["name"] for c in inspector.get_columns(tbl)}
            for col in cols:
                if col in tbl_cols:
                    conn.execute(text(f"ALTER TABLE {tbl} DROP COLUMN {col}"))

        if "soil_samples" in existing_tables:
            conn.execute(text("DROP TABLE IF EXISTS soil_samples"))


if __name__ == "__main__":
    rollback_migration()

