"""Safe, idempotent additive migration for SoilSample identity and lab-evidence columns.

Adds:
1. `soil_samples` table if missing.
2. `farmers.is_reviewer` (NOT NULL DEFAULT FALSE).
3. `fields.{farm_id, village, district, state, latitude, longitude}`.
4. `soil_images.{soil_sample_id, photo_capture_stage, image_sha256, image_dhash,
   camera_device, lighting_condition, color_card_present, scale_ref_present}`.
5. `soil_tests.{soil_sample_id, is_qc_duplicate, organic_carbon, n_method, p_method,
   k_method, ph_method, oc_method, moisture_method, lab_report_id, lab_evidence_ref,
   laboratory_name, evidence_review_status, evidence_reviewer_id, evidence_review_date,
   rejection_reason}`.
6. Non-unique and partial-unique indexes (after verifying 0 duplicate non-null values).

Does NOT run automatically on app startup; run explicitly only when approved.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from sqlalchemy import create_engine, inspect, text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.database import Base
from app.models import SoilSample  # noqa: F401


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

    is_sqlite = engine.url.drivername.startswith("sqlite")

    # 1. Create soil_samples table if missing
    Base.metadata.create_all(engine, tables=[SoilSample.__table__])

    # 2. farmers.is_reviewer
    _add_columns_if_missing(
        engine,
        "farmers",
        [("is_reviewer", "BOOLEAN NOT NULL DEFAULT FALSE", "BOOLEAN NOT NULL DEFAULT 0")],
    )

    # 3. fields geographic & farm_id columns
    _add_columns_if_missing(
        engine,
        "fields",
        [
            ("farm_id", "VARCHAR(64)", "VARCHAR(64)"),
            ("village", "VARCHAR(120)", "VARCHAR(120)"),
            ("district", "VARCHAR(120)", "VARCHAR(120)"),
            ("state", "VARCHAR(120)", "VARCHAR(120)"),
            ("latitude", "DOUBLE PRECISION", "FLOAT"),
            ("longitude", "DOUBLE PRECISION", "FLOAT"),
        ],
    )

    # 4. soil_images identity & hash columns
    _add_columns_if_missing(
        engine,
        "soil_images",
        [
            ("soil_sample_id", "INTEGER REFERENCES soil_samples(id) ON DELETE SET NULL", "INTEGER REFERENCES soil_samples(id) ON DELETE SET NULL"),
            ("photo_capture_stage", "VARCHAR(40)", "VARCHAR(40)"),
            ("image_sha256", "VARCHAR(64)", "VARCHAR(64)"),
            ("image_dhash", "VARCHAR(16)", "VARCHAR(16)"),
            ("camera_device", "VARCHAR(120)", "VARCHAR(120)"),
            ("lighting_condition", "VARCHAR(40)", "VARCHAR(40)"),
            ("color_card_present", "BOOLEAN", "BOOLEAN"),
            ("scale_ref_present", "BOOLEAN", "BOOLEAN"),
        ],
    )

    # 5. soil_tests sample linkage, per-assay methods & lab evidence columns
    _add_columns_if_missing(
        engine,
        "soil_tests",
        [
            ("soil_sample_id", "INTEGER REFERENCES soil_samples(id) ON DELETE SET NULL", "INTEGER REFERENCES soil_samples(id) ON DELETE SET NULL"),
            ("is_qc_duplicate", "BOOLEAN NOT NULL DEFAULT FALSE", "BOOLEAN NOT NULL DEFAULT 0"),
            ("organic_carbon", "DOUBLE PRECISION", "FLOAT"),
            ("n_method", "VARCHAR(80)", "VARCHAR(80)"),
            ("p_method", "VARCHAR(80)", "VARCHAR(80)"),
            ("k_method", "VARCHAR(80)", "VARCHAR(80)"),
            ("ph_method", "VARCHAR(80)", "VARCHAR(80)"),
            ("oc_method", "VARCHAR(80)", "VARCHAR(80)"),
            ("moisture_method", "VARCHAR(80)", "VARCHAR(80)"),
            ("lab_report_id", "VARCHAR(120)", "VARCHAR(120)"),
            ("lab_evidence_ref", "VARCHAR(500)", "VARCHAR(500)"),
            ("laboratory_name", "VARCHAR(160)", "VARCHAR(160)"),
            ("evidence_review_status", "VARCHAR(40)", "VARCHAR(40)"),
            ("evidence_reviewer_id", "INTEGER REFERENCES farmers(id) ON DELETE SET NULL", "INTEGER REFERENCES farmers(id) ON DELETE SET NULL"),
            ("evidence_review_date", "TIMESTAMP WITH TIME ZONE", "DATETIME"),
            ("rejection_reason", "VARCHAR(500)", "VARCHAR(500)"),
        ],
    )

    # 6. Indexes + duplicate checks before partial unique indexes
    with engine.begin() as conn:
        for stmt in (
            "CREATE INDEX IF NOT EXISTS ix_fields_farm_id ON fields (farm_id)",
            "CREATE INDEX IF NOT EXISTS ix_soil_images_soil_sample_id ON soil_images (soil_sample_id)",
            "CREATE INDEX IF NOT EXISTS ix_soil_images_image_sha256 ON soil_images (image_sha256)",
            "CREATE INDEX IF NOT EXISTS ix_soil_images_image_dhash ON soil_images (image_dhash)",
            "CREATE INDEX IF NOT EXISTS ix_soil_tests_soil_sample_id ON soil_tests (soil_sample_id)",
            "CREATE INDEX IF NOT EXISTS ix_soil_tests_evidence_review_status ON soil_tests (evidence_review_status)",
        ):
            conn.execute(text(stmt))

        dup_primary = conn.execute(
            text(
                "SELECT soil_sample_id, COUNT(*) FROM soil_tests "
                "WHERE soil_sample_id IS NOT NULL AND is_qc_duplicate = FALSE "
                "GROUP BY soil_sample_id HAVING COUNT(*) > 1"
            )
        ).fetchall()
        if not dup_primary:
            conn.execute(
                text(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_soil_tests_primary_sample "
                    "ON soil_tests (soil_sample_id) "
                    "WHERE soil_sample_id IS NOT NULL AND is_qc_duplicate = "
                    + ("0" if is_sqlite else "FALSE")
                )
            )

        dup_sha = conn.execute(
            text(
                "SELECT image_sha256, COUNT(*) FROM soil_images "
                "WHERE image_sha256 IS NOT NULL GROUP BY image_sha256 HAVING COUNT(*) > 1"
            )
        ).fetchall()
        if not dup_sha:
            conn.execute(
                text(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_soil_images_sha256 "
                    "ON soil_images (image_sha256) WHERE image_sha256 IS NOT NULL"
                )
            )


if __name__ == "__main__":
    run_migration()

