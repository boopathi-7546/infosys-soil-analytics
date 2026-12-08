"""Tests for Phase E7.5.4 Verified Paired Soil Dataset Exporter."""
import csv
import hashlib
import io
import uuid
from datetime import datetime, timezone

import pytest
from PIL import Image
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app import config
from app.database import Base
from app.models import Farmer, Field, SoilImage, SoilSample, SoilTest
from app.services.storage import save_evidence, save_image
from ml.export_verified_paired_dataset import export_verified_paired_dataset
from ml.validate_paired_soil_dataset import validate_paired_csv


@pytest.fixture()
def isolated_storage(tmp_path, monkeypatch):
    up_dir = tmp_path / "uploads"
    ev_dir = tmp_path / "evidence"
    up_dir.mkdir(parents=True, exist_ok=True)
    ev_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "UPLOAD_DIR", up_dir)
    monkeypatch.setattr(config, "EVIDENCE_DIR", ev_dir)
    return up_dir, ev_dir


def _make_jpg_bytes(color: tuple[int, int, int] = (110, 80, 50)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=color).save(buf, format="JPEG")
    return buf.getvalue()


def _make_pdf_bytes(tag: bytes) -> bytes:
    return b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\n% " + tag + b"\n%%EOF\n"


def _seed_pair(
    db,
    *,
    tag: str,
    verification_status: str = "laboratory_verified",
    review_status: str = "EVIDENCE_APPROVED",
    attach_evidence: bool = True,
    tamper_ev_sha: bool = False,
    link_sample: bool = True,
    attach_image: bool = True,
    photo_stage: str = "pre_bagging_in_situ",
    is_qc_duplicate: bool = False,
    n_unit: str = "kg/ha",
    ph_val: float = 6.5,
    cross_field_image: bool = False,
    img_color: tuple[int, int, int] | None = None,
    omit_image_sha256: bool = False,
):
    farmer = Farmer(
        full_name=f"Secret Farmer {tag}",
        email=f"secret.{tag}.{uuid.uuid4().hex[:6]}@example.com",
        hashed_password="x",
        is_active=True,
    )
    reviewer = Farmer(
        full_name=f"Reviewer {tag}",
        email=f"rev.{tag}.{uuid.uuid4().hex[:6]}@example.com",
        hashed_password="x",
        is_active=True,
        is_reviewer=True,
    )
    db.add_all([farmer, reviewer])
    db.flush()

    field = Field(
        farmer_id=farmer.id,
        name=f"Field {tag}",
        farmer_name=farmer.full_name,
        farm_id=f"FARM_{tag}",
        latitude=11.01,
        longitude=76.95,
    )
    other_field = Field(farmer_id=farmer.id, name=f"Other {tag}", farm_id=f"OTHER_{tag}")
    db.add_all([field, other_field])
    db.flush()

    sample = None
    if link_sample:
        sample = SoilSample(
            field_id=field.id,
            sample_id=f"SAMPLE_{tag}",
            collection_linkage_id=f"LINK_{tag}",
            sample_depth_cm=15.0,
        )
        db.add(sample)
        db.flush()

    ev_ref = None
    ev_sha = None
    if attach_evidence:
        ev_bytes = _make_pdf_bytes(tag.encode("utf-8"))
        ev_ref = save_evidence(field.id, "pdf", ev_bytes)
        ev_sha = ("0" * 64) if tamper_ev_sha else hashlib.sha256(ev_bytes).hexdigest()

    st = SoilTest(
        field_id=field.id,
        soil_sample_id=sample.id if sample else None,
        is_qc_duplicate=is_qc_duplicate,
        nitrogen=220.0,
        phosphorus=22.0,
        potassium=190.0,
        nitrogen_unit=n_unit,
        phosphorus_unit="kg/ha",
        potassium_unit="kg/ha",
        ph=ph_val,
        organic_matter=2.1,
        organic_carbon=1.2,
        moisture=28.0,
        testing_method="Alkaline KMnO4 / Olsen P / NH4OAc K",
        sample_depth_cm=15.0,
        verification_status=verification_status,
        lab_report_id=f"LAB-{tag}" if attach_evidence else None,
        lab_evidence_ref=ev_ref,
        laboratory_name="TNAU Coimbatore" if attach_evidence else None,
        evidence_review_status=review_status,
        evidence_reviewer_id=reviewer.id if review_status == "EVIDENCE_APPROVED" else None,
        evidence_review_date=datetime(2026, 12, 1, tzinfo=timezone.utc) if review_status == "EVIDENCE_APPROVED" else None,
        evidence_sha256=ev_sha,
        evidence_content_type="application/pdf" if attach_evidence else None,
        evidence_size_bytes=120 if attach_evidence else None,
        evidence_submitted_by_farmer_id=farmer.id if attach_evidence else None,
        evidence_submitted_at=datetime(2026, 12, 1, tzinfo=timezone.utc) if attach_evidence else None,
    )
    db.add(st)
    db.flush()

    if attach_image and sample is not None:
        img_bytes = _make_jpg_bytes(img_color or (hash(tag) % 200 + 10, 90, 60))
        img_rel = save_image(other_field.id if cross_field_image else field.id, img_bytes)
        img = SoilImage(
            field_id=other_field.id if cross_field_image else field.id,
            soil_test_id=st.id,
            soil_sample_id=sample.id,
            photo_capture_stage=photo_stage,
            image_sha256=None if omit_image_sha256 else hashlib.sha256(img_bytes).hexdigest(),
            file_path=img_rel,
            original_filename="soil.jpg",
            original_format="JPEG",
            size_bytes=len(img_bytes),
            width=64,
            height=64,
            blur_score=100.0,
        )
        db.add(img)
    db.commit()
    return st


def test_exporter_eligibility_exclusions_determinism_and_no_mutation(isolated_storage, tmp_path):
    up_dir, _ = isolated_storage
    eng = create_engine(f"sqlite:///{tmp_path / 'exp.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(eng)
    LocalSession = sessionmaker(bind=eng, autoflush=False)
    with LocalSession() as db:
        # 1. Valid approved pair (should be exported)
        _seed_pair(db, tag="OK_01", img_color=(10, 20, 30))
        # 2. Pending & Rejected & Unverified (excluded)
        _seed_pair(db, tag="PEND_01", verification_status="user_entered_unverified", review_status="PENDING_EVIDENCE_REVIEW", img_color=(40, 20, 30))
        _seed_pair(db, tag="REJ_01", verification_status="user_entered_unverified", review_status="EVIDENCE_REJECTED", img_color=(70, 20, 30))
        # 3. Missing evidence, SHA mismatch, missing sample, missing image, liquid extract
        _seed_pair(db, tag="NOEV_01", attach_evidence=False, img_color=(100, 20, 30))
        _seed_pair(db, tag="SHABAD_01", tamper_ev_sha=True, img_color=(130, 20, 30))
        _seed_pair(db, tag="NOSAMP_01", link_sample=False)
        _seed_pair(db, tag="NOIMG_01", attach_image=False)
        _seed_pair(db, tag="LIQ_01", photo_stage="liquid_extract", img_color=(160, 20, 30))
        # 4. QC duplicate, cross-field image, invalid unit, invalid pH
        _seed_pair(db, tag="QC_01", is_qc_duplicate=True, img_color=(190, 20, 30))
        _seed_pair(db, tag="CROSS_01", cross_field_image=True, img_color=(220, 20, 30))
        _seed_pair(db, tag="UNIT_01", n_unit="lbs/acre", img_color=(10, 120, 30))
        _seed_pair(db, tag="PHBAD_01", ph_val=19.0, img_color=(10, 200, 30))
        # 5. Duplicate image SHA-256 across two approved samples -> second excluded
        _seed_pair(db, tag="DUPIMG_A", img_color=(99, 99, 99))
        _seed_pair(db, tag="DUPIMG_B", img_color=(99, 99, 99), omit_image_sha256=True)

        before_counts = db.query(SoilTest).count()
        out_csv = tmp_path / "export" / "verified.csv"
        fixed_ts = datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc)
        res1 = export_verified_paired_dataset(db, out_csv, exported_at=fixed_ts)

        # Must refuse to overwrite without overwrite=True
        with pytest.raises(FileExistsError):
            export_verified_paired_dataset(db, out_csv, exported_at=fixed_ts)

        # Deterministic second export
        out_csv2 = tmp_path / "export" / "verified2.csv"
        res2 = export_verified_paired_dataset(db, out_csv2, exported_at=fixed_ts)
        assert res1.csv_sha256 == res2.csv_sha256

        # DB untouched
        assert db.query(SoilTest).count() == before_counts

    assert res1.eligible_count == 2  # OK_01 and DUPIMG_A
    assert res1.qc_duplicate_count == 1
    assert res1.excluded_counts["not_laboratory_verified"] == 2
    assert res1.excluded_counts["missing_evidence_metadata"] == 1
    assert res1.excluded_counts["evidence_sha256_mismatch"] == 1
    assert res1.excluded_counts["missing_soil_sample_linkage"] == 1
    assert res1.excluded_counts["missing_raw_soil_image"] == 1
    assert res1.excluded_counts["invalid_or_liquid_extract_photo_stage"] == 1
    assert res1.excluded_counts["qc_duplicate_excluded"] == 1
    assert res1.excluded_counts["cross_farm_or_field_image_mismatch"] == 1
    assert res1.excluded_counts["invalid_npk_unit"] == 1
    assert res1.excluded_counts["invalid_or_missing_lab_values"] == 1
    assert res1.excluded_counts["duplicate_image_sha256"] == 1

    # Verify CSV contains no farmer PII (no email/full_name) and only approved rows
    raw_text = out_csv.read_text(encoding="utf-8")
    assert "Secret Farmer" not in raw_text
    assert "@example.com" not in raw_text
    with open(out_csv, "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["sample_id"] for r in rows] == ["SAMPLE_DUPIMG_A", "SAMPLE_OK_01"]

    # Validate exported CSV with ml/validate_paired_soil_dataset.py (strict gate preserved)
    report = validate_paired_csv(out_csv, images_dir=up_dir, min_required=1)
    assert report.evidence_approved_pairs == 2
    assert report.evidence_pending_pairs == 0
    assert report.evidence_rejected_pairs == 0
    eng.dispose()


def test_postgresql_live_export_preserves_db_and_reports_zero_eligible(tmp_path):
    """Real PostgreSQL read-only export check against soildb."""
    from dotenv import dotenv_values

    pg_url = dotenv_values(".env").get("DATABASE_URL") or "postgresql+psycopg2://soil:soil@localhost:5432/soildb"
    if not pg_url.startswith("postgresql"):
        pytest.skip("PostgreSQL not configured")
    eng = create_engine(pg_url, pool_pre_ping=True)
    try:
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        eng.dispose()
        pytest.skip(f"PostgreSQL unavailable: {exc}")

    PgSession = sessionmaker(bind=eng, autoflush=False)
    with PgSession() as db:
        out_csv = tmp_path / "pg_export.csv"
        res = export_verified_paired_dataset(db, out_csv)
        assert res.eligible_count == 0
        assert res.source_db_counts["soil_tests"] >= 31
        assert res.excluded_counts.get("not_laboratory_verified") == res.source_db_counts["soil_tests"]
    eng.dispose()
