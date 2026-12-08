"""Tests for Phase E7.3 SoilSample identity, evidence columns, migration, and rollback."""
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from fastapi.testclient import TestClient

from app.main import app
from app.models import Farmer, Field, SoilImage, SoilSample, SoilTest
from scripts.migrate_add_sample_identity_and_evidence import run_migration
from scripts.rollback_sample_identity_and_evidence import rollback_migration


def _make_sqlite_engine(db_path):
    eng = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})

    @event.listens_for(eng, "connect")
    def _fk_on(dbapi_conn, _):
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

    return eng


def test_soil_sample_multi_image_qc_and_fk_constraints(tmp_path):
    eng = _make_sqlite_engine(tmp_path / "e73.db")
    # Create full schema via Base.metadata + partial unique index via migration
    from app.database import Base

    Base.metadata.create_all(eng)
    run_migration(eng)

    with Session(eng) as db:
        farmer = Farmer(full_name="Reviewer One", email="rev@example.com", hashed_password="h", is_reviewer=False)
        db.add(farmer)
        db.flush()
        field = Field(farmer_id=farmer.id, name="Plot A", farm_id="FARM_01", district="Erode", state="Tamil Nadu")
        db.add(field)
        db.flush()

        sample = SoilSample(
            field_id=field.id,
            sample_id="SAMPLE_0001",
            collection_linkage_id="BAG_TN_ERD_0001",
            sample_depth_cm=15.0,
            crop_type="Rice",
            consent_id="CONSENT_001",
        )
        db.add(sample)
        db.flush()

        # Multiple images linked to one SoilSample
        img1 = SoilImage(
            field_id=field.id,
            soil_sample_id=sample.id,
            photo_capture_stage="pre_bagging_in_situ",
            image_sha256="a" * 64,
            image_dhash="1" * 16,
            file_path="1/a.jpg",
            original_format="JPEG",
            size_bytes=1000,
            width=224,
            height=224,
            blur_score=100.0,
        )
        img2 = SoilImage(
            field_id=field.id,
            soil_sample_id=sample.id,
            photo_capture_stage="composite_tray_pre_quartering",
            image_sha256="b" * 64,
            image_dhash="2" * 16,
            file_path="1/b.jpg",
            original_format="JPEG",
            size_bytes=1000,
            width=224,
            height=224,
            blur_score=100.0,
        )
        db.add_all([img1, img2])

        # Primary SoilTest + QC duplicate linked to same SoilSample
        st_primary = SoilTest(
            field_id=field.id,
            soil_sample_id=sample.id,
            is_qc_duplicate=False,
            nitrogen=120.0,
            phosphorus=20.0,
            potassium=180.0,
            ph=6.5,
            organic_matter=2.0,
            organic_carbon=1.16,
            moisture=30.0,
            n_method="Alkaline KMnO4",
            p_method="Olsen",
            k_method="NH4OAc",
            lab_report_id="TNAU-001",
            evidence_review_status="PENDING_EVIDENCE_REVIEW",
        )
        st_qc = SoilTest(
            field_id=field.id,
            soil_sample_id=sample.id,
            is_qc_duplicate=True,
            nitrogen=118.0,
            phosphorus=21.0,
            potassium=178.0,
            ph=6.5,
            organic_matter=2.0,
            moisture=30.0,
        )
        db.add_all([st_primary, st_qc])
        db.commit()

        db.refresh(sample)
        assert len(sample.images) == 2
        assert len(sample.soil_tests) == 2

        # Duplicate sample_id blocked
        dup_sample = SoilSample(
            field_id=field.id,
            sample_id="SAMPLE_0001",
            collection_linkage_id="BAG_TN_ERD_0002",
        )
        db.add(dup_sample)
        try:
            db.commit()
            assert False, "Expected IntegrityError for duplicate sample_id"
        except IntegrityError:
            db.rollback()

        # Second primary SoilTest (is_qc_duplicate=False) for same SoilSample blocked by uq_soil_tests_primary_sample
        second_primary = SoilTest(
            field_id=field.id,
            soil_sample_id=sample.id,
            is_qc_duplicate=False,
            nitrogen=100.0,
            phosphorus=15.0,
            potassium=150.0,
            ph=6.4,
            organic_matter=1.8,
            moisture=25.0,
        )
        db.add(second_primary)
        try:
            db.commit()
            assert False, "Expected IntegrityError for second primary SoilTest on same SoilSample"
        except IntegrityError:
            db.rollback()

        # Deleting SoilSample sets soil_sample_id=NULL on SoilImage & SoilTest (ON DELETE SET NULL)
        db.delete(sample)
        db.commit()
        assert db.get(SoilImage, img1.id).soil_sample_id is None
        assert db.get(SoilTest, st_primary.id).soil_sample_id is None


def test_reviewer_privilege_cannot_be_self_assigned_via_register():
    with TestClient(app) as client:
        res = client.post(
            "/api/auth/register",
            json={
                "full_name": "Self Reviewer Attempt",
                "email": "self.rev@example.com",
                "password": "password123",
                "is_reviewer": True,
            },
        )
        assert res.status_code == 201, res.text
        assert res.json()["farmer"]["is_reviewer"] is False


def test_isolated_legacy_migration_and_rollback(tmp_path):
    eng = _make_sqlite_engine(tmp_path / "legacy.db")
    with eng.begin() as conn:
        conn.execute(text("CREATE TABLE farmers (id INTEGER PRIMARY KEY, full_name VARCHAR(120), email VARCHAR(255), hashed_password VARCHAR(255), is_active BOOLEAN)"))
        conn.execute(text("INSERT INTO farmers (id, full_name, email, hashed_password, is_active) VALUES (1, 'Legacy', 'legacy@example.com', 'x', 1)"))
        conn.execute(text("CREATE TABLE fields (id INTEGER PRIMARY KEY, farmer_id INTEGER, name VARCHAR(120))"))
        conn.execute(text("INSERT INTO fields (id, farmer_id, name) VALUES (1, 1, 'Legacy Plot')"))
        conn.execute(text("CREATE TABLE soil_tests (id INTEGER PRIMARY KEY, field_id INTEGER, nitrogen FLOAT, phosphorus FLOAT, potassium FLOAT, ph FLOAT, organic_matter FLOAT, moisture FLOAT, verification_status VARCHAR(40))"))
        conn.execute(text("INSERT INTO soil_tests VALUES (1, 1, 100.0, 20.0, 150.0, 6.5, 2.0, 30.0, 'user_entered_unverified')"))
        conn.execute(text("CREATE TABLE soil_images (id INTEGER PRIMARY KEY, field_id INTEGER, soil_test_id INTEGER, file_path VARCHAR(500))"))
        conn.execute(text("INSERT INTO soil_images VALUES (1, 1, 1, '1/legacy.jpg')"))

    run_migration(eng)
    run_migration(eng)  # idempotent

    insp = inspect(eng)
    assert "soil_samples" in insp.get_table_names()
    assert "is_reviewer" in {c["name"] for c in insp.get_columns("farmers")}
    assert "farm_id" in {c["name"] for c in insp.get_columns("fields")}
    assert "image_sha256" in {c["name"] for c in insp.get_columns("soil_images")}
    assert "lab_report_id" in {c["name"] for c in insp.get_columns("soil_tests")}

    with eng.connect() as conn:
        st_row = conn.execute(text("SELECT soil_sample_id, verification_status FROM soil_tests WHERE id = 1")).fetchone()
        assert st_row[0] is None
        assert st_row[1] == "user_entered_unverified"

    rollback_migration(eng)
    insp_after = inspect(eng)
    assert "soil_samples" not in insp_after.get_table_names()
    assert "is_reviewer" not in {c["name"] for c in insp_after.get_columns("farmers")}
    with eng.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM soil_tests")).scalar() == 1

