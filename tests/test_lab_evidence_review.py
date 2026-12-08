"""Tests for Phase E7.5.3 reviewer authorization, evidence approval/rejection, audit trail, and replacement."""
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.orm import Session, sessionmaker

from app import config
from app.database import SessionLocal, get_db
from app.main import app
from app.models import EvidenceReviewEvent, Farmer, SoilTest
from scripts.migrate_add_evidence_review_events import run_migration as run_rev_migration
from scripts.rollback_evidence_review_events import rollback_migration as rollback_rev_migration


@pytest.fixture()
def isolated_evidence_dir(tmp_path, monkeypatch):
    ev_dir = tmp_path / "evidence_review"
    ev_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "EVIDENCE_DIR", ev_dir)
    return ev_dir


@pytest.fixture()
def client(isolated_evidence_dir):
    with TestClient(app) as c:
        yield c


def _make_pdf(tag: bytes) -> bytes:
    return b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\n% " + tag + b"\n%%EOF\n"


def _register_farmer(client: TestClient, email: str, is_reviewer: bool = False) -> tuple[dict, int]:
    res = client.post(
        "/api/auth/register",
        json={"full_name": "Test User", "email": email, "password": "password123", "is_reviewer": True},
    )
    if res.status_code == 400:
        res = client.post("/api/auth/login", json={"email": email, "password": "password123"})
    else:
        # Registration must NEVER honor client-supplied is_reviewer=True
        assert res.json()["farmer"]["is_reviewer"] is False

    farmer_id = res.json()["farmer"]["id"]
    if is_reviewer:
        with SessionLocal() as db:
            f = db.get(Farmer, farmer_id)
            f.is_reviewer = True
            db.commit()
    hdrs = {"Authorization": f"Bearer {res.json()['access_token']}"}
    return hdrs, farmer_id


def _create_test_with_evidence(client: TestClient, hdrs: dict, tag: bytes) -> tuple[int, int, dict]:
    fid = client.post("/api/fields", json={"name": f"Plot {tag.decode(errors='ignore')}"}, headers=hdrs).json()["id"]
    st_id = client.post(
        f"/api/fields/{fid}/soil-tests",
        json={"nitrogen": 120.0, "phosphorus": 25.0, "potassium": 180.0, "ph": 6.5, "organic_matter": 1.8, "moisture": 32.0},
        headers=hdrs,
    ).json()["id"]
    up = client.post(
        f"/api/soil-tests/{st_id}/evidence",
        data={"lab_report_id": f"R-{tag.decode(errors='ignore')}", "laboratory_name": "TNAU"},
        files={"file": ("report.pdf", _make_pdf(tag), "application/pdf")},
        headers=hdrs,
    )
    assert up.status_code == 201, up.text
    return fid, st_id, up.json()


def test_reviewer_auth_401_403_and_idor(client):
    farmer_hdrs, _ = _register_farmer(client, "rev.farmer1@example.com", is_reviewer=False)
    other_hdrs, _ = _register_farmer(client, "rev.farmer2@example.com", is_reviewer=False)
    reviewer_hdrs, _ = _register_farmer(client, "rev.reviewer1@example.com", is_reviewer=True)
    _, st_id, _ = _create_test_with_evidence(client, farmer_hdrs, b"auth1")

    # Unauthenticated -> 401
    assert client.get("/api/reviewer/evidence/pending").status_code == 401
    assert client.post(f"/api/soil-tests/{st_id}/evidence/approve").status_code == 401
    assert client.post(f"/api/soil-tests/{st_id}/evidence/reject", json={"rejection_reason": "bad"}).status_code == 401

    # Ordinary farmer -> 403 on reviewer endpoints
    assert client.get("/api/reviewer/evidence/pending", headers=farmer_hdrs).status_code == 403
    assert client.post(f"/api/soil-tests/{st_id}/evidence/approve", headers=other_hdrs).status_code == 403
    assert client.post(
        f"/api/soil-tests/{st_id}/evidence/reject",
        json={"rejection_reason": "bad"},
        headers=other_hdrs,
    ).status_code == 403

    # IDOR: unrelated ordinary farmer still gets 404 on metadata & file; reviewer can inspect
    assert client.get(f"/api/soil-tests/{st_id}/evidence", headers=other_hdrs).status_code == 404
    assert client.get(f"/api/soil-tests/{st_id}/evidence/file", headers=other_hdrs).status_code == 404
    assert client.get(f"/api/soil-tests/{st_id}/evidence", headers=reviewer_hdrs).status_code == 200
    assert client.get(f"/api/soil-tests/{st_id}/evidence/file", headers=reviewer_hdrs).status_code == 200


def test_anti_self_approval_and_queue_filtering(client):
    rev_hdrs, _ = _register_farmer(client, "rev.self@example.com", is_reviewer=True)
    other_hdrs, _ = _register_farmer(client, "rev.other@example.com", is_reviewer=False)

    _, own_st_id, _ = _create_test_with_evidence(client, rev_hdrs, b"self_owned")
    _, other_st_id, _ = _create_test_with_evidence(client, other_hdrs, b"other_owned")

    # Reviewer cannot approve or reject their own submission
    assert client.post(f"/api/soil-tests/{own_st_id}/evidence/approve", headers=rev_hdrs).status_code == 403
    assert client.post(
        f"/api/soil-tests/{own_st_id}/evidence/reject",
        json={"rejection_reason": "Trying self reject"},
        headers=rev_hdrs,
    ).status_code == 403

    # Reviewer pending queue excludes reviewer's own submission/field, includes other_st_id
    q = client.get("/api/reviewer/evidence/pending", headers=rev_hdrs)
    assert q.status_code == 200
    q_ids = {item["soil_test_id"] for item in q.json()}
    assert own_st_id not in q_ids
    assert other_st_id in q_ids


def test_approve_valid_evidence_and_prevent_repeated_or_conflicting_decisions(client):
    farmer_hdrs, _ = _register_farmer(client, "rev.app.f@example.com", is_reviewer=False)
    rev_hdrs, rev_id = _register_farmer(client, "rev.app.r@example.com", is_reviewer=True)
    _, st_id, ev = _create_test_with_evidence(client, farmer_hdrs, b"valid_app")

    res = client.post(f"/api/soil-tests/{st_id}/evidence/approve", headers=rev_hdrs)
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["evidence_review_status"] == "EVIDENCE_APPROVED"
    assert body["verification_status"] == "laboratory_verified"
    assert body["evidence_reviewer_id"] == rev_id
    assert body["evidence_review_date"] is not None
    assert body["evidence_sha256"] == ev["evidence_sha256"]
    assert body["review_event"]["decision"] == "EVIDENCE_APPROVED"
    assert body["review_event"]["reviewer_id"] == rev_id

    # Repeated approval and conflicting rejection both blocked with 409
    assert client.post(f"/api/soil-tests/{st_id}/evidence/approve", headers=rev_hdrs).status_code == 409
    assert client.post(
        f"/api/soil-tests/{st_id}/evidence/reject",
        json={"rejection_reason": "Too late"},
        headers=rev_hdrs,
    ).status_code == 409

    # Approved report cannot be overwritten via upload
    res_reuse = client.post(
        f"/api/soil-tests/{st_id}/evidence",
        data={"lab_report_id": "R-NEW", "laboratory_name": "TNAU"},
        files={"file": ("new.pdf", _make_pdf(b"reuse_blocked"), "application/pdf")},
        headers=farmer_hdrs,
    )
    assert res_reuse.status_code == 409


def test_approval_rejects_missing_or_corrupted_sha256_evidence(client, isolated_evidence_dir):
    farmer_hdrs, _ = _register_farmer(client, "rev.corrupt.f@example.com", is_reviewer=False)
    rev_hdrs, _ = _register_farmer(client, "rev.corrupt.r@example.com", is_reviewer=True)

    _, st_missing, ev_missing = _create_test_with_evidence(client, farmer_hdrs, b"missing_disk")
    (isolated_evidence_dir / ev_missing["lab_evidence_ref"]).unlink()
    assert client.post(f"/api/soil-tests/{st_missing}/evidence/approve", headers=rev_hdrs).status_code == 404

    _, st_corrupt, ev_corrupt = _create_test_with_evidence(client, farmer_hdrs, b"corrupt_disk")
    (isolated_evidence_dir / ev_corrupt["lab_evidence_ref"]).write_bytes(b"tampered bytes")
    assert client.post(f"/api/soil-tests/{st_corrupt}/evidence/approve", headers=rev_hdrs).status_code == 409


def test_reject_requires_reason_never_verifies_and_allows_replacement_preserving_audit(client, isolated_evidence_dir):
    farmer_hdrs, _ = _register_farmer(client, "rev.rej.f@example.com", is_reviewer=False)
    rev_hdrs, _ = _register_farmer(client, "rev.rej.r@example.com", is_reviewer=True)
    _, st_id, ev1 = _create_test_with_evidence(client, farmer_hdrs, b"rej_v1")

    # Blank reason -> 422
    assert client.post(
        f"/api/soil-tests/{st_id}/evidence/reject",
        json={"rejection_reason": "   "},
        headers=rev_hdrs,
    ).status_code == 422

    # Valid rejection -> EVIDENCE_REJECTED, remains unverified
    rej = client.post(
        f"/api/soil-tests/{st_id}/evidence/reject",
        json={"rejection_reason": "Blurry scan; lab stamp unreadable"},
        headers=rev_hdrs,
    )
    assert rej.status_code == 200, rej.text
    assert rej.json()["evidence_review_status"] == "EVIDENCE_REJECTED"
    assert rej.json()["verification_status"] == "user_entered_unverified"
    assert rej.json()["rejection_reason"] == "Blurry scan; lab stamp unreadable"

    # Conflicting/repeated decision after rejection -> 409
    assert client.post(f"/api/soil-tests/{st_id}/evidence/approve", headers=rev_hdrs).status_code == 409
    assert client.post(
        f"/api/soil-tests/{st_id}/evidence/reject",
        json={"rejection_reason": "Again"},
        headers=rev_hdrs,
    ).status_code == 409

    # Resubmitting the exact same rejected SHA-256 is blocked by uq_soil_tests_evidence_sha256 -> 409
    same_res = client.post(
        f"/api/soil-tests/{st_id}/evidence",
        data={"lab_report_id": "R-SAME", "laboratory_name": "TNAU"},
        files={"file": ("same.pdf", _make_pdf(b"rej_v1"), "application/pdf")},
        headers=farmer_hdrs,
    )
    assert same_res.status_code == 409

    # Replacing with a newly corrected file succeeds, resets to PENDING + unverified, and preserves old file & event
    rep = client.post(
        f"/api/soil-tests/{st_id}/evidence",
        data={"lab_report_id": "R-V2", "laboratory_name": "TNAU"},
        files={"file": ("v2.pdf", _make_pdf(b"rej_v2_fixed"), "application/pdf")},
        headers=farmer_hdrs,
    )
    assert rep.status_code == 201, rep.text
    assert rep.json()["evidence_review_status"] == "PENDING_EVIDENCE_REVIEW"
    assert rep.json()["verification_status"] == "user_entered_unverified"
    assert (isolated_evidence_dir / ev1["lab_evidence_ref"]).is_file()

    # Now approve the replacement
    app_res = client.post(f"/api/soil-tests/{st_id}/evidence/approve", headers=rev_hdrs)
    assert app_res.status_code == 200
    assert app_res.json()["verification_status"] == "laboratory_verified"

    # Verify both historical audit events are preserved in order
    with SessionLocal() as db:
        events = db.scalars(
            select(EvidenceReviewEvent)
            .where(EvidenceReviewEvent.soil_test_id == st_id)
            .order_by(EvidenceReviewEvent.id.asc())
        ).all()
        assert len(events) == 2
        assert events[0].decision == "EVIDENCE_REJECTED"
        assert events[0].evidence_sha256 == ev1["evidence_sha256"]
        assert events[1].decision == "EVIDENCE_APPROVED"
        assert events[1].evidence_sha256 == rep.json()["evidence_sha256"]


def test_audit_event_atomicity_on_commit_failure(client, monkeypatch):
    farmer_hdrs, _ = _register_farmer(client, "rev.atom.f@example.com", is_reviewer=False)
    rev_hdrs, _ = _register_farmer(client, "rev.atom.r@example.com", is_reviewer=True)
    _, st_id, _ = _create_test_with_evidence(client, farmer_hdrs, b"atom_test")

    orig_commit = Session.commit

    def _fail_commit(self):
        for obj in self.new:
            if isinstance(obj, EvidenceReviewEvent):
                raise RuntimeError("Simulated review commit failure")
        return orig_commit(self)

    monkeypatch.setattr(Session, "commit", _fail_commit)
    with pytest.raises(RuntimeError, match="Simulated review commit failure"):
        client.post(f"/api/soil-tests/{st_id}/evidence/approve", headers=rev_hdrs)

    with SessionLocal() as db:
        st = db.get(SoilTest, st_id)
        assert st.evidence_review_status == "PENDING_EVIDENCE_REVIEW"
        assert st.verification_status == "user_entered_unverified"
        ev_count = db.query(EvidenceReviewEvent).filter(EvidenceReviewEvent.soil_test_id == st_id).count()
        assert ev_count == 0


def test_review_events_migration_idempotency_and_rollback(tmp_path):
    db_file = tmp_path / "rev_mig.db"
    eng = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    with eng.begin() as conn:
        conn.execute(text("CREATE TABLE farmers (id INTEGER PRIMARY KEY)"))
        conn.execute(text("CREATE TABLE soil_tests (id INTEGER PRIMARY KEY)"))

    run_rev_migration(eng)
    run_rev_migration(eng)
    insp = inspect(eng)
    assert "evidence_review_events" in set(insp.get_table_names())

    rollback_rev_migration(eng)
    insp2 = inspect(eng)
    assert "evidence_review_events" not in set(insp2.get_table_names())
    eng.dispose()


def test_postgresql_concurrent_approve_and_reject_serialize(isolated_evidence_dir):
    """Real PostgreSQL concurrency test verifying simultaneous approve/reject produce [200, 409] and 1 event."""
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
    f_email = f"pg.rev.f.{tag}@example.com"
    r_email = f"pg.rev.r.{tag}@example.com"
    created_ids = []
    try:
        with TestClient(app) as pg_client:
            reg_f = pg_client.post(
                "/api/auth/register",
                json={"full_name": "PG Farmer", "email": f_email, "password": "password123"},
            )
            reg_r = pg_client.post(
                "/api/auth/register",
                json={"full_name": "PG Reviewer", "email": r_email, "password": "password123"},
            )
            f_hdrs = {"Authorization": f"Bearer {reg_f.json()['access_token']}"}
            r_hdrs = {"Authorization": f"Bearer {reg_r.json()['access_token']}"}
            f_id = reg_f.json()["farmer"]["id"]
            r_id = reg_r.json()["farmer"]["id"]
            created_ids = [f_id, r_id]

            with PgSessionLocal() as db:
                rev_user = db.get(Farmer, r_id)
                rev_user.is_reviewer = True
                db.commit()

            fid = pg_client.post("/api/fields", json={"name": f"PG Rev Plot {tag}"}, headers=f_hdrs).json()["id"]
            st_id = pg_client.post(
                f"/api/fields/{fid}/soil-tests",
                json={"nitrogen": 120.0, "phosphorus": 25.0, "potassium": 180.0, "ph": 6.5, "organic_matter": 1.8, "moisture": 32.0},
                headers=f_hdrs,
            ).json()["id"]
            up = pg_client.post(
                f"/api/soil-tests/{st_id}/evidence",
                data={"lab_report_id": f"PG-REV-{tag}", "laboratory_name": "PG Lab"},
                files={"file": ("pg_rev.pdf", _make_pdf(f"pg_rev_{tag}".encode()), "application/pdf")},
                headers=f_hdrs,
            )
            assert up.status_code == 201

            barrier = threading.Barrier(2)

            def _approve():
                with TestClient(app) as c:
                    barrier.wait(timeout=5)
                    return c.post(f"/api/soil-tests/{st_id}/evidence/approve", headers=r_hdrs)

            def _reject():
                with TestClient(app) as c:
                    barrier.wait(timeout=5)
                    return c.post(
                        f"/api/soil-tests/{st_id}/evidence/reject",
                        json={"rejection_reason": "Concurrent reject"},
                        headers=r_hdrs,
                    )

            with ThreadPoolExecutor(max_workers=2) as pool:
                fa = pool.submit(_approve)
                fr = pool.submit(_reject)
                ra, rr = fa.result(), fr.result()

            assert sorted([ra.status_code, rr.status_code]) == [200, 409]
            with PgSessionLocal() as db:
                events = db.query(EvidenceReviewEvent).filter(EvidenceReviewEvent.soil_test_id == st_id).all()
                assert len(events) == 1
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(orig_overrides)
        if created_ids:
            with PgSessionLocal() as db:
                for fid_del in created_ids:
                    farmer = db.get(Farmer, fid_del)
                    if farmer is not None:
                        db.delete(farmer)
                db.commit()
        real_pg_engine.dispose()

