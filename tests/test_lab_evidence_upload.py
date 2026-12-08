"""Tests for Phase E7.5.2 / E7.5.2.2 secure laboratory evidence upload and storage reliability."""
import io
import json
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import Session, sessionmaker

from app import config
from app.database import Base, SessionLocal, get_db
from app.main import app
from app.models import Farmer, Field, SoilTest
from app.routers.soil_tests import normalize_evidence_review_status
from app.services import storage
from app.services.storage import read_evidence, save_evidence
from scripts.migrate_add_evidence_metadata_columns import run_migration as run_ev_migration
from scripts.rollback_evidence_metadata_columns import rollback_migration as rollback_ev_migration


@pytest.fixture()
def isolated_evidence_dir(tmp_path, monkeypatch):
    ev_dir = tmp_path / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "EVIDENCE_DIR", ev_dir)
    return ev_dir


@pytest.fixture()
def client(isolated_evidence_dir):
    with TestClient(app) as c:
        yield c


def _register_and_create_test(client: TestClient, email: str) -> tuple[dict, int, int]:
    res = client.post(
        "/api/auth/register",
        json={"full_name": "Evidence Farmer", "email": email, "password": "password123"},
    )
    if res.status_code == 400:
        res = client.post("/api/auth/login", json={"email": email, "password": "password123"})
    hdrs = {"Authorization": f"Bearer {res.json()['access_token']}"}
    fid = client.post("/api/fields", json={"name": "Evidence Plot"}, headers=hdrs).json()["id"]
    st_id = client.post(
        f"/api/fields/{fid}/soil-tests",
        json={"nitrogen": 120.0, "phosphorus": 25.0, "potassium": 180.0, "ph": 6.5, "organic_matter": 1.8, "moisture": 32.0},
        headers=hdrs,
    ).json()["id"]
    return hdrs, fid, st_id


def _make_pdf_bytes(tag: bytes = b"1") -> bytes:
    return b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\n% " + tag + b"\n%%EOF\n"


def _make_img_bytes(fmt: str = "JPEG", seed_color: tuple[int, int, int] = (120, 90, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (120, 120), color=seed_color).save(buf, format=fmt)
    return buf.getvalue()


def test_valid_pdf_jpeg_png_uploads_and_remain_unverified(client):
    hdrs_a, _, st_pdf = _register_and_create_test(client, "ev.pdf@example.com")
    hdrs_b, _, st_jpg = _register_and_create_test(client, "ev.jpg@example.com")
    hdrs_c, _, st_png = _register_and_create_test(client, "ev.png@example.com")

    # 1. Valid PDF upload (client lies with text/plain MIME, server inspects %PDF- signature)
    res_pdf = client.post(
        f"/api/soil-tests/{st_pdf}/evidence",
        data={"lab_report_id": "TNAU-001", "laboratory_name": "TNAU Coimbatore"},
        files={"file": ("report.txt", _make_pdf_bytes(b"pdf1"), "text/plain")},
        headers=hdrs_a,
    )
    assert res_pdf.status_code == 201, res_pdf.text
    d = res_pdf.json()
    assert d["evidence_review_status"] == "PENDING_EVIDENCE_REVIEW"
    assert d["verification_status"] == "user_entered_unverified"
    assert d["content_type"] == "application/pdf"
    assert len(d["evidence_sha256"]) == 64

    # 2. Valid JPEG & PNG uploads
    res_jpg = client.post(
        f"/api/soil-tests/{st_jpg}/evidence",
        data={"lab_report_id": "TNAU-002", "laboratory_name": "TNAU Madurai"},
        files={"file": ("scan.jpg", _make_img_bytes("JPEG", (10, 20, 30)), "image/jpeg")},
        headers=hdrs_b,
    )
    assert res_jpg.status_code == 201, res_jpg.text
    assert res_jpg.json()["content_type"] == "image/jpeg"

    res_png = client.post(
        f"/api/soil-tests/{st_png}/evidence",
        data={"lab_report_id": "TNAU-003", "laboratory_name": "TNAU Trichy"},
        files={"file": ("scan.png", _make_img_bytes("PNG", (40, 50, 60)), "image/png")},
        headers=hdrs_c,
    )
    assert res_png.status_code == 201, res_png.text
    assert res_png.json()["content_type"] == "image/png"


def test_invalid_signature_oversized_and_path_traversal(client, monkeypatch):
    hdrs, _, st_id = _register_and_create_test(client, "ev.sec@example.com")

    # Invalid signature disguised as .pdf
    res_bad = client.post(
        f"/api/soil-tests/{st_id}/evidence",
        data={"lab_report_id": "R1", "laboratory_name": "Lab"},
        files={"file": ("fake.pdf", b"not a pdf at all", "application/pdf")},
        headers=hdrs,
    )
    assert res_bad.status_code == 422

    # Oversized file (> MAX_EVIDENCE_MB)
    monkeypatch.setattr(config, "MAX_EVIDENCE_MB", 0)
    res_big = client.post(
        f"/api/soil-tests/{st_id}/evidence",
        data={"lab_report_id": "R1", "laboratory_name": "Lab"},
        files={"file": ("big.pdf", _make_pdf_bytes(b"big"), "application/pdf")},
        headers=hdrs,
    )
    assert res_big.status_code == 413

    # Storage path-traversal guard
    with pytest.raises(FileNotFoundError):
        read_evidence("../../.env")


def test_duplicate_sha256_overwrite_prevention_and_idor_access(client):
    hdrs_a, fid_a, st_a1 = _register_and_create_test(client, "ev.dup.a@example.com")
    st_a2 = client.post(
        f"/api/fields/{fid_a}/soil-tests",
        json={"nitrogen": 110.0, "phosphorus": 22.0, "potassium": 170.0, "ph": 6.6, "organic_matter": 1.9, "moisture": 31.0},
        headers=hdrs_a,
    ).json()["id"]
    hdrs_b, _, _ = _register_and_create_test(client, "ev.dup.b@example.com")

    pdf_bytes = _make_pdf_bytes(b"unique_report")
    res1 = client.post(
        f"/api/soil-tests/{st_a1}/evidence",
        data={"lab_report_id": "R-100", "laboratory_name": "TNAU"},
        files={"file": ("r100.pdf", pdf_bytes, "application/pdf")},
        headers=hdrs_a,
    )
    assert res1.status_code == 201

    # Overwriting existing evidence on same soil test -> 409
    res_overwrite = client.post(
        f"/api/soil-tests/{st_a1}/evidence",
        data={"lab_report_id": "R-101", "laboratory_name": "TNAU"},
        files={"file": ("r101.pdf", _make_pdf_bytes(b"other"), "application/pdf")},
        headers=hdrs_a,
    )
    assert res_overwrite.status_code == 409

    # Uploading exact same SHA-256 PDF to a second soil test -> 409
    res_dup = client.post(
        f"/api/soil-tests/{st_a2}/evidence",
        data={"lab_report_id": "R-102", "laboratory_name": "TNAU"},
        files={"file": ("dup.pdf", pdf_bytes, "application/pdf")},
        headers=hdrs_a,
    )
    assert res_dup.status_code == 409

    # Owner can fetch metadata & binary; unauthorized user gets 404
    assert client.get(f"/api/soil-tests/{st_a1}/evidence", headers=hdrs_a).status_code == 200
    res_file = client.get(f"/api/soil-tests/{st_a1}/evidence/file", headers=hdrs_a)
    assert res_file.status_code == 200
    assert res_file.headers.get("x-content-type-options") == "nosniff"
    assert "attachment;" in res_file.headers.get("content-disposition", "")
    assert client.get(f"/api/soil-tests/{st_a1}/evidence", headers=hdrs_b).status_code == 404
    assert client.get(f"/api/soil-tests/{st_a1}/evidence/file", headers=hdrs_b).status_code == 404
    assert client.get(f"/api/soil-tests/{st_a1}/evidence").status_code == 401


def test_temp_file_cleanup_on_atomic_replace_failure(isolated_evidence_dir, monkeypatch):
    def _boom_replace(src, dst):
        raise OSError("Simulated atomic replace failure")

    monkeypatch.setattr(os, "replace", _boom_replace)
    with pytest.raises(OSError, match="Simulated atomic replace failure"):
        save_evidence(99, "pdf", _make_pdf_bytes(b"replace_fail"))

    field_dir = isolated_evidence_dir / "99"
    leftover = list(field_dir.glob("*")) if field_dir.exists() else []
    assert leftover == []


def test_db_commit_failure_rolls_back_and_deletes_uncommitted_file(client, isolated_evidence_dir, monkeypatch):
    hdrs, fid, st_id = _register_and_create_test(client, "ev.dberr@example.com")

    orig_commit = Session.commit

    def _fail_commit(self):
        # Fail only when saving lab_evidence_ref
        for obj in self.dirty:
            if isinstance(obj, SoilTest) and obj.lab_evidence_ref:
                raise RuntimeError("Simulated DB commit failure")
        return orig_commit(self)

    monkeypatch.setattr(Session, "commit", _fail_commit)
    with pytest.raises(RuntimeError, match="Simulated DB commit failure"):
        client.post(
            f"/api/soil-tests/{st_id}/evidence",
            data={"lab_report_id": "ERR-1", "laboratory_name": "TNAU"},
            files={"file": ("err.pdf", _make_pdf_bytes(b"dberr"), "application/pdf")},
            headers=hdrs,
        )

    # DB must remain unlinked (404 on metadata) and no evidence file left on disk
    assert client.get(f"/api/soil-tests/{st_id}/evidence", headers=hdrs).status_code == 404
    field_dir = isolated_evidence_dir / str(fid)
    assert list(field_dir.glob("*.pdf")) == []


def test_cleanup_failure_does_not_mask_original_exception(client, isolated_evidence_dir, monkeypatch):
    hdrs, _, st_id = _register_and_create_test(client, "ev.cleanfail@example.com")

    orig_commit = Session.commit

    def _fail_commit(self):
        for obj in self.dirty:
            if isinstance(obj, SoilTest) and obj.lab_evidence_ref:
                raise RuntimeError("Original commit error")
        return orig_commit(self)

    def _fail_unlink(self, missing_ok=False):
        raise OSError("Simulated unlink failure")

    monkeypatch.setattr(Session, "commit", _fail_commit)
    monkeypatch.setattr(Path, "unlink", _fail_unlink)

    with pytest.raises(RuntimeError, match="Original commit error"):
        client.post(
            f"/api/soil-tests/{st_id}/evidence",
            data={"lab_report_id": "CLN-1", "laboratory_name": "TNAU"},
            files={"file": ("cln.pdf", _make_pdf_bytes(b"cln"), "application/pdf")},
            headers=hdrs,
        )


def test_missing_file_missing_metadata_and_legacy_registry_compatibility(client, isolated_evidence_dir):
    hdrs, fid, st_id = _register_and_create_test(client, "ev.legacy@example.com")
    rel_path = f"{fid}/legacy_report.pdf"
    legacy_file = isolated_evidence_dir / rel_path
    legacy_file.parent.mkdir(parents=True, exist_ok=True)
    legacy_bytes = _make_pdf_bytes(b"legacy_pdf")
    legacy_file.write_bytes(legacy_bytes)

    # Write legacy .evidence_registry.json while DB metadata columns remain NULL
    reg_path = isolated_evidence_dir / ".evidence_registry.json"
    reg_path.write_text(
        json.dumps(
            {
                "by_ref": {
                    rel_path: {
                        "sha256": "a" * 64,
                        "submitted_by_farmer_id": 1,
                        "submitted_at": "2026-12-01T00:00:00+00:00",
                        "content_type": "application/pdf",
                        "size_bytes": len(legacy_bytes),
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    with SessionLocal() as db:
        st = db.get(SoilTest, st_id)
        st.lab_report_id = "LEG-001"
        st.laboratory_name = "Legacy Lab"
        st.lab_evidence_ref = rel_path
        st.evidence_review_status = "APPROVED"  # legacy E5 alias
        db.commit()

    meta_res = client.get(f"/api/soil-tests/{st_id}/evidence", headers=hdrs)
    assert meta_res.status_code == 200
    meta_data = meta_res.json()
    assert meta_data["evidence_review_status"] == "EVIDENCE_APPROVED"
    assert meta_data["evidence_sha256"] == "a" * 64
    assert meta_data["content_type"] == "application/pdf"

    file_res = client.get(f"/api/soil-tests/{st_id}/evidence/file", headers=hdrs)
    assert file_res.status_code == 200
    assert file_res.content == legacy_bytes

    # Remove file on disk and registry -> metadata still 200 (safe fallback), file 404
    legacy_file.unlink()
    reg_path.unlink()
    assert client.get(f"/api/soil-tests/{st_id}/evidence", headers=hdrs).status_code == 200
    assert client.get(f"/api/soil-tests/{st_id}/evidence/file", headers=hdrs).status_code == 404


def test_status_tampering_ignored_and_alias_normalization(client):
    hdrs, _, st_id = _register_and_create_test(client, "ev.tamper@example.com")
    res = client.post(
        f"/api/soil-tests/{st_id}/evidence",
        data={
            "lab_report_id": "TMP-1",
            "laboratory_name": "TNAU",
            "evidence_review_status": "EVIDENCE_APPROVED",
            "verification_status": "laboratory_verified",
        },
        files={"file": ("tmp.pdf", _make_pdf_bytes(b"tamper"), "application/pdf")},
        headers=hdrs,
    )
    assert res.status_code == 201
    body = res.json()
    assert body["evidence_review_status"] == "PENDING_EVIDENCE_REVIEW"
    assert body["verification_status"] == "user_entered_unverified"

    assert normalize_evidence_review_status("APPROVED") == "EVIDENCE_APPROVED"
    assert normalize_evidence_review_status("REJECTED") == "EVIDENCE_REJECTED"
    assert normalize_evidence_review_status("PENDING_EVIDENCE_REVIEW") == "PENDING_EVIDENCE_REVIEW"


def test_migration_idempotency_and_row_preservation(tmp_path):
    db_file = tmp_path / "mig_test.db"
    eng = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    with eng.begin() as conn:
        conn.execute(text("CREATE TABLE farmers (id INTEGER PRIMARY KEY)"))
        conn.execute(text("INSERT INTO farmers (id) VALUES (1)"))
        conn.execute(
            text(
                "CREATE TABLE soil_tests ("
                "id INTEGER PRIMARY KEY, field_id INTEGER, verification_status VARCHAR(40), "
                "lab_evidence_ref VARCHAR(500))"
            )
        )
        conn.execute(
            text(
                "INSERT INTO soil_tests (id, field_id, verification_status, lab_evidence_ref) "
                "VALUES (10, 1, 'user_entered_unverified', '1/existing.pdf')"
            )
        )

    # Run migration twice (idempotent)
    run_ev_migration(eng)
    run_ev_migration(eng)

    insp = inspect(eng)
    cols = {c["name"] for c in insp.get_columns("soil_tests")}
    assert {
        "evidence_sha256",
        "evidence_content_type",
        "evidence_size_bytes",
        "evidence_submitted_by_farmer_id",
        "evidence_submitted_at",
    }.issubset(cols)
    idxs = {i["name"] for i in insp.get_indexes("soil_tests")}
    assert "ix_soil_tests_evidence_sha256" in idxs
    assert "uq_soil_tests_evidence_sha256" in idxs

    with eng.connect() as conn:
        row = conn.execute(
            text("SELECT id, verification_status, lab_evidence_ref FROM soil_tests WHERE id = 10")
        ).fetchone()
        assert tuple(row) == (10, "user_entered_unverified", "1/existing.pdf")

    # Rollback preserves existing row
    rollback_ev_migration(eng)
    with eng.connect() as conn:
        row = conn.execute(
            text("SELECT id, verification_status, lab_evidence_ref FROM soil_tests WHERE id = 10")
        ).fetchone()
        assert tuple(row) == (10, "user_entered_unverified", "1/existing.pdf")
    eng.dispose()


def test_postgresql_concurrent_duplicate_sha256_and_winner_file_preserved(isolated_evidence_dir, monkeypatch):
    """Real PostgreSQL concurrency test verifying uq_soil_tests_evidence_sha256 and winner file safety."""
    from dotenv import dotenv_values

    pg_url = dotenv_values(".env").get("DATABASE_URL") or "postgresql+psycopg2://soil:soil@localhost:5432/soildb"
    if not pg_url.startswith("postgresql"):
        pytest.skip("PostgreSQL not configured")
    real_pg_engine = create_engine(pg_url, pool_pre_ping=True)
    try:
        with real_pg_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        real_pg_engine.dispose()
        pytest.skip(f"PostgreSQL unavailable: {exc}")

    PgSessionLocal = sessionmaker(bind=real_pg_engine, autoflush=False)

    def _pg_override_get_db():
        db = PgSessionLocal()
        try:
            yield db
        finally:
            db.close()

    orig_overrides = dict(app.dependency_overrides)
    app.dependency_overrides[get_db] = _pg_override_get_db

    tag = uuid.uuid4().hex[:10]
    email = f"pg.conc.{tag}@example.com"
    pdf_bytes = _make_pdf_bytes(f"pg_concurrent_{tag}".encode("utf-8"))

    created_farmer_id = None
    try:
        with TestClient(app) as pg_client:
            reg = pg_client.post(
                "/api/auth/register",
                json={"full_name": "PG Conc", "email": email, "password": "password123"},
            )
            assert reg.status_code in (200, 201), reg.text
            hdrs = {"Authorization": f"Bearer {reg.json()['access_token']}"}
            fid = pg_client.post("/api/fields", json={"name": f"PG Plot {tag}"}, headers=hdrs).json()["id"]
            st1 = pg_client.post(
                f"/api/fields/{fid}/soil-tests",
                json={"nitrogen": 100.0, "phosphorus": 20.0, "potassium": 150.0, "ph": 6.5, "organic_matter": 1.5, "moisture": 30.0},
                headers=hdrs,
            ).json()["id"]
            st2 = pg_client.post(
                f"/api/fields/{fid}/soil-tests",
                json={"nitrogen": 105.0, "phosphorus": 21.0, "potassium": 155.0, "ph": 6.5, "organic_matter": 1.5, "moisture": 30.0},
                headers=hdrs,
            ).json()["id"]
            st3 = pg_client.post(
                f"/api/fields/{fid}/soil-tests",
                json={"nitrogen": 110.0, "phosphorus": 22.0, "potassium": 160.0, "ph": 6.5, "organic_matter": 1.5, "moisture": 30.0},
                headers=hdrs,
            ).json()["id"]

            with PgSessionLocal() as db:
                farmer = db.query(Farmer).filter(Farmer.email == email).first()
                created_farmer_id = farmer.id

            # 1. Concurrent identical SHA-256 uploads: 1 wins (201), 1 hits unique constraint (409), winner file stays intact
            barrier = threading.Barrier(2)

            def _upload(st_id: int, report_id: str, payload: bytes):
                with TestClient(app) as worker_client:
                    barrier.wait(timeout=5)
                    return worker_client.post(
                        f"/api/soil-tests/{st_id}/evidence",
                        data={"lab_report_id": report_id, "laboratory_name": "PG Lab"},
                        files={"file": (f"{report_id}.pdf", payload, "application/pdf")},
                        headers=hdrs,
                    )

            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(_upload, st1, f"PG-1-{tag}", pdf_bytes)
                f2 = pool.submit(_upload, st2, f"PG-2-{tag}", pdf_bytes)
                r1, r2 = f1.result(), f2.result()

            codes = sorted([r1.status_code, r2.status_code])
            assert codes == [201, 409], f"Expected [201, 409], got {(r1.status_code, r1.text)} and {(r2.status_code, r2.text)}"

            winner = r1 if r1.status_code == 201 else r2
            winner_ref = winner.json()["lab_evidence_ref"]
            assert (isolated_evidence_dir / winner_ref).is_file(), "Losing upload deleted winner's file!"
            remaining_pdfs = list((isolated_evidence_dir / str(fid)).glob("*.pdf"))
            assert len(remaining_pdfs) == 1

            # 2. Concurrent distinct uploads to same SoilTest (tests with_for_update row lock): 1 wins (201), 1 gets 409
            barrier2 = threading.Barrier(2)

            def _upload_same_test(report_id: str, payload: bytes):
                with TestClient(app) as worker_client:
                    barrier2.wait(timeout=5)
                    return worker_client.post(
                        f"/api/soil-tests/{st3}/evidence",
                        data={"lab_report_id": report_id, "laboratory_name": "PG Lab"},
                        files={"file": (f"{report_id}.pdf", payload, "application/pdf")},
                        headers=hdrs,
                    )

            with ThreadPoolExecutor(max_workers=2) as pool:
                f3 = pool.submit(_upload_same_test, f"PG-3A-{tag}", _make_pdf_bytes(f"d1_{tag}".encode()))
                f4 = pool.submit(_upload_same_test, f"PG-3B-{tag}", _make_pdf_bytes(f"d2_{tag}".encode()))
                r3, r4 = f3.result(), f4.result()

            assert sorted([r3.status_code, r4.status_code]) == [201, 409]
            winner2 = r3 if r3.status_code == 201 else r4
            assert (isolated_evidence_dir / winner2.json()["lab_evidence_ref"]).is_file()
            assert len(list((isolated_evidence_dir / str(fid)).glob("*.pdf"))) == 2
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(orig_overrides)
        if created_farmer_id is not None:
            with PgSessionLocal() as db:
                farmer = db.get(Farmer, created_farmer_id)
                if farmer is not None:
                    db.delete(farmer)
                    db.commit()
        real_pg_engine.dispose()

