"""Isolated tests for Phase E7.6.1 SoilSample registration and retrieval API."""
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.database import get_db
from app.main import app
from app.models import Farmer


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def _register_and_create_field(client: TestClient, email: str, field_name: str = "Plot A") -> tuple[dict, int]:
    res = client.post(
        "/api/auth/register",
        json={"full_name": "Sample Farmer", "email": email, "password": "password123", "is_reviewer": True},
    )
    if res.status_code == 400:
        res = client.post("/api/auth/login", json={"email": email, "password": "password123"})
    else:
        assert res.json()["farmer"]["is_reviewer"] is False
    hdrs = {"Authorization": f"Bearer {res.json()['access_token']}"}
    fid = client.post("/api/fields", json={"name": field_name}, headers=hdrs).json()["id"]
    return hdrs, fid


def test_soil_sample_registration_validation_duplicates_and_ownership(client):
    hdrs_a, fid_a = _register_and_create_field(client, "ss.a@example.com", "Field A")
    hdrs_b, fid_b = _register_and_create_field(client, "ss.b@example.com", "Field B")

    # 1. Unauthenticated access -> 401
    assert client.post(
        "/api/soil-samples",
        json={"field_id": fid_a, "sample_id": "SAMPLE_U1", "collection_linkage_id": "LINK_U1"},
    ).status_code == 401
    assert client.get("/api/soil-samples").status_code == 401
    assert client.get("/api/soil-samples/1").status_code == 401

    # 2. Successful registration
    res = client.post(
        "/api/soil-samples",
        json={
            "field_id": fid_a,
            "sample_id": "SAMPLE_E761_001",
            "collection_linkage_id": "BAG_TN_CBE_001",
            "sample_depth_cm": 15.0,
            "crop_type": "Paddy",
            "crop_stage": "Vegetative",
            "consent_id": "CONSENT_001",
        },
        headers=hdrs_a,
    )
    assert res.status_code == 201, res.text
    created = res.json()
    assert created["field_id"] == fid_a
    assert created["sample_id"] == "SAMPLE_E761_001"
    assert created["collection_linkage_id"] == "BAG_TN_CBE_001"
    assert created["sample_depth_cm"] == 15.0

    # 3. Missing / blank / invalid metadata or forbidden extra farmer_id -> 422
    assert client.post(
        "/api/soil-samples",
        json={"field_id": fid_a, "collection_linkage_id": "LINK_MISS"},
        headers=hdrs_a,
    ).status_code == 422
    assert client.post(
        "/api/soil-samples",
        json={"field_id": fid_a, "sample_id": "   ", "collection_linkage_id": "LINK_BLANK"},
        headers=hdrs_a,
    ).status_code == 422
    assert client.post(
        "/api/soil-samples",
        json={"field_id": fid_a, "sample_id": "SAMPLE_DEP", "collection_linkage_id": "LINK_DEP", "sample_depth_cm": -5},
        headers=hdrs_a,
    ).status_code == 422
    assert client.post(
        "/api/soil-samples",
        json={"field_id": fid_a, "sample_id": "SAMPLE_EX", "collection_linkage_id": "LINK_EX", "farmer_id": 999},
        headers=hdrs_a,
    ).status_code == 422

    # 4. Duplicate sample_id -> 409
    assert client.post(
        "/api/soil-samples",
        json={"field_id": fid_a, "sample_id": "SAMPLE_E761_001", "collection_linkage_id": "BAG_NEW_002"},
        headers=hdrs_a,
    ).status_code == 409

    # 5. Duplicate collection_linkage_id -> 409
    assert client.post(
        "/api/soil-samples",
        json={"field_id": fid_a, "sample_id": "SAMPLE_E761_002", "collection_linkage_id": "BAG_TN_CBE_001"},
        headers=hdrs_a,
    ).status_code == 409

    # 6. Registering sample on another farmer's field -> 404
    assert client.post(
        "/api/soil-samples",
        json={"field_id": fid_b, "sample_id": "SAMPLE_IDOR", "collection_linkage_id": "LINK_IDOR"},
        headers=hdrs_a,
    ).status_code == 404

    # 7. Listing ownership & retrieval IDOR
    client.post(
        "/api/soil-samples",
        json={"field_id": fid_b, "sample_id": "SAMPLE_B_001", "collection_linkage_id": "BAG_B_001"},
        headers=hdrs_b,
    )
    list_a = client.get("/api/soil-samples", headers=hdrs_a)
    assert list_a.status_code == 200
    assert [s["sample_id"] for s in list_a.json()] == ["SAMPLE_E761_001"]
    assert client.get(f"/api/soil-samples?field_id={fid_b}", headers=hdrs_a).status_code == 404

    assert client.get(f"/api/soil-samples/{created['id']}", headers=hdrs_a).status_code == 200
    assert client.get(f"/api/soil-samples/{created['sample_id']}", headers=hdrs_a).status_code == 200
    assert client.get(f"/api/soil-samples/{created['id']}", headers=hdrs_b).status_code == 404
    assert client.get(f"/api/soil-samples/{created['sample_id']}", headers=hdrs_b).status_code == 404


def test_postgresql_concurrent_duplicate_soil_sample_registration():
    """Real PostgreSQL concurrency test verifying duplicate sample_id returns [201, 409]."""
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

    PgSessionLocal = sessionmaker(bind=eng, autoflush=False)

    def _pg_override():
        db = PgSessionLocal()
        try:
            yield db
        finally:
            db.close()

    orig = dict(app.dependency_overrides)
    app.dependency_overrides[get_db] = _pg_override
    tag = uuid.uuid4().hex[:10]
    email = f"pg.ss.{tag}@example.com"
    created_farmer_id = None
    try:
        with TestClient(app) as c:
            reg = c.post(
                "/api/auth/register",
                json={"full_name": "PG Sample", "email": email, "password": "password123"},
            )
            created_farmer_id = reg.json()["farmer"]["id"]
            hdrs = {"Authorization": f"Bearer {reg.json()['access_token']}"}
            fid = c.post("/api/fields", json={"name": f"PG SS Plot {tag}"}, headers=hdrs).json()["id"]

            barrier = threading.Barrier(2)

            def _create(linkage: str):
                with TestClient(app) as wc:
                    barrier.wait(timeout=5)
                    return wc.post(
                        "/api/soil-samples",
                        json={
                            "field_id": fid,
                            "sample_id": f"SAMPLE_CONC_{tag}",
                            "collection_linkage_id": linkage,
                        },
                        headers=hdrs,
                    )

            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(_create, f"LINK_1_{tag}")
                f2 = pool.submit(_create, f"LINK_2_{tag}")
                r1, r2 = f1.result(), f2.result()

            assert sorted([r1.status_code, r2.status_code]) == [201, 409]
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(orig)
        if created_farmer_id is not None:
            with PgSessionLocal() as db:
                f = db.get(Farmer, created_farmer_id)
                if f is not None:
                    db.delete(f)
                    db.commit()
        eng.dispose()

