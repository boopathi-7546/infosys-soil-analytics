"""Isolated tests for Phase E7.6.2 raw-soil image upload integration with SoilSample."""
import base64
import hashlib
import io
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from app import config
from app.database import get_db
from app.main import app
from app.models import Farmer, SoilImage
from app.services.storage import read_image


@pytest.fixture()
def isolated_upload_dir(tmp_path, monkeypatch):
    up_dir = tmp_path / "uploads"
    up_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "UPLOAD_DIR", up_dir)
    return up_dir


@pytest.fixture()
def client(isolated_upload_dir):
    with TestClient(app) as c:
        yield c


def _make_soil_jpg(seed: int) -> bytes:
    """Create a sharp, textured RGB JPEG that passes blur and validation checks."""
    img = Image.new("RGB", (128, 128), color=(110 + (seed % 40), 75, 45))
    draw = ImageDraw.Draw(img)
    for i in range(0, 128, 8):
        draw.line([(i, 0), (127 - i, 127)], fill=(40, 30, 20), width=2)
        draw.rectangle([i, i, i + 4, i + 4], fill=(180, 140, 90))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _setup_farmer_field_sample(client: TestClient, email: str, tag: str) -> tuple[dict, int, int, int]:
    res = client.post(
        "/api/auth/register",
        json={"full_name": "Img Farmer", "email": email, "password": "password123"},
    )
    if res.status_code == 400:
        res = client.post("/api/auth/login", json={"email": email, "password": "password123"})
    hdrs = {"Authorization": f"Bearer {res.json()['access_token']}"}
    f1 = client.post("/api/fields", json={"name": f"Field1 {tag}"}, headers=hdrs).json()["id"]
    f2 = client.post("/api/fields", json={"name": f"Field2 {tag}"}, headers=hdrs).json()["id"]
    s1 = client.post(
        "/api/soil-samples",
        json={
            "field_id": f1,
            "sample_id": f"SAMPLE_{tag}",
            "collection_linkage_id": f"LINK_{tag}",
        },
        headers=hdrs,
    ).json()["id"]
    return hdrs, f1, f2, s1


def test_sample_linked_upload_stage_validation_sha256_and_metadata(client, isolated_upload_dir):
    hdrs_a, f1_a, f2_a, s1_a = _setup_farmer_field_sample(client, "img.e762.a@example.com", "A1")
    hdrs_b, f1_b, _, s1_b = _setup_farmer_field_sample(client, "img.e762.b@example.com", "B1")

    # 1. Successful sample-linked multipart upload
    jpg1 = _make_soil_jpg(1)
    res_ok = client.post(
        f"/api/fields/{f1_a}/images",
        data={
            "soil_sample_id": str(s1_a),
            "photo_capture_stage": "pre_bagging_in_situ",
            "camera_device": "Pixel 8",
            "lighting_condition": "natural_daylight",
            "color_card_present": "true",
            "scale_ref_present": "true",
        },
        files={"file": ("soil1.jpg", jpg1, "image/jpeg")},
        headers=hdrs_a,
    )
    assert res_ok.status_code == 201, res_ok.text
    img_out = res_ok.json()["image"]
    assert img_out["soil_sample_id"] == s1_a
    assert img_out["photo_capture_stage"] == "pre_bagging_in_situ"
    assert img_out["camera_device"] == "Pixel 8"
    assert img_out["lighting_condition"] == "natural_daylight"
    assert img_out["color_card_present"] is True
    assert img_out["scale_ref_present"] is True
    assert len(img_out["image_sha256"]) == 64

    # Verify stored bytes SHA-256 matches DB image_sha256
    from app.database import SessionLocal
    with SessionLocal() as db:
        db_img = db.get(SoilImage, img_out["id"])
        disk_bytes = read_image(db_img.file_path)
        assert hashlib.sha256(disk_bytes).hexdigest() == img_out["image_sha256"]

    # 2. Successful base64 sample-linked upload
    jpg2 = _make_soil_jpg(2)
    b64 = "data:image/jpeg;base64," + base64.b64encode(jpg2).decode("ascii")
    res_b64 = client.post(
        "/api/images/upload-base64",
        json={
            "field_id": f1_a,
            "image_data": b64,
            "soil_sample_id": s1_a,
            "photo_capture_stage": "composite_tray_pre_quartering",
        },
        headers=hdrs_a,
    )
    assert res_b64.status_code == 201, res_b64.text
    assert res_b64.json()["image"]["photo_capture_stage"] == "composite_tray_pre_quartering"

    # 3. Missing photo_capture_stage when soil_sample_id is provided -> 422
    assert client.post(
        f"/api/fields/{f1_a}/images",
        data={"soil_sample_id": str(s1_a)},
        files={"file": ("soil3.jpg", _make_soil_jpg(3), "image/jpeg")},
        headers=hdrs_a,
    ).status_code == 422

    # 4. Invalid/non-existent soil_sample_id -> 404
    assert client.post(
        f"/api/fields/{f1_a}/images",
        data={"soil_sample_id": "999999", "photo_capture_stage": "core_exposed_face"},
        files={"file": ("soil4.jpg", _make_soil_jpg(4), "image/jpeg")},
        headers=hdrs_a,
    ).status_code == 404

    # 5. Sample belonging to another farmer -> 404
    assert client.post(
        f"/api/fields/{f1_a}/images",
        data={"soil_sample_id": str(s1_b), "photo_capture_stage": "core_exposed_face"},
        files={"file": ("soil5.jpg", _make_soil_jpg(5), "image/jpeg")},
        headers=hdrs_a,
    ).status_code == 404

    # 6. Field/sample mismatch (same farmer, wrong field) -> 422
    assert client.post(
        f"/api/fields/{f2_a}/images",
        data={"soil_sample_id": str(s1_a), "photo_capture_stage": "core_exposed_face"},
        files={"file": ("soil6.jpg", _make_soil_jpg(6), "image/jpeg")},
        headers=hdrs_a,
    ).status_code == 422

    # 7. liquid_extract and unsupported stages -> 422
    assert client.post(
        f"/api/fields/{f1_a}/images",
        data={"soil_sample_id": str(s1_a), "photo_capture_stage": "liquid_extract"},
        files={"file": ("liq.jpg", _make_soil_jpg(7), "image/jpeg")},
        headers=hdrs_a,
    ).status_code == 422
    assert client.post(
        f"/api/fields/{f1_a}/images",
        data={"soil_sample_id": str(s1_a), "photo_capture_stage": "unknown_stage"},
        files={"file": ("unk.jpg", _make_soil_jpg(8), "image/jpeg")},
        headers=hdrs_a,
    ).status_code == 422

    # 8. Duplicate image SHA-256 -> 409
    assert client.post(
        f"/api/fields/{f1_b}/images",
        data={"soil_sample_id": str(s1_b), "photo_capture_stage": "core_exposed_face"},
        files={"file": ("dup.jpg", jpg1, "image/jpeg")},
        headers=hdrs_b,
    ).status_code == 409

    # 9. Backward-compatible upload without soil_sample_id/stage still works
    res_compat = client.post(
        f"/api/fields/{f1_a}/images",
        files={"file": ("compat.jpg", _make_soil_jpg(9), "image/jpeg")},
        headers=hdrs_a,
    )
    assert res_compat.status_code == 201
    assert res_compat.json()["image"]["soil_sample_id"] is None


def test_invalid_format_oversized_and_db_failure_cleanup(client, isolated_upload_dir, monkeypatch):
    hdrs, f1, _, s1 = _setup_farmer_field_sample(client, "img.e762.err@example.com", "ERR1")

    # Invalid file format -> 422
    assert client.post(
        f"/api/fields/{f1}/images",
        data={"soil_sample_id": str(s1), "photo_capture_stage": "pre_bagging_in_situ"},
        files={"file": ("bad.jpg", b"not an image", "image/jpeg")},
        headers=hdrs,
    ).status_code == 422

    # Oversized -> 413
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 0)
    assert client.post(
        f"/api/fields/{f1}/images",
        data={"soil_sample_id": str(s1), "photo_capture_stage": "pre_bagging_in_situ"},
        files={"file": ("big.jpg", _make_soil_jpg(10), "image/jpeg")},
        headers=hdrs,
    ).status_code == 413
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 10)

    # DB commit failure rolls back and deletes file on disk
    orig_commit = Session.commit

    def _fail_commit(self):
        for obj in self.new:
            if isinstance(obj, SoilImage):
                raise RuntimeError("Simulated image DB commit failure")
        return orig_commit(self)

    monkeypatch.setattr(Session, "commit", _fail_commit)
    with pytest.raises(RuntimeError, match="Simulated image DB commit failure"):
        client.post(
            f"/api/fields/{f1}/images",
            data={"soil_sample_id": str(s1), "photo_capture_stage": "pre_bagging_in_situ"},
            files={"file": ("fail.jpg", _make_soil_jpg(11), "image/jpeg")},
            headers=hdrs,
        )
    assert list((isolated_upload_dir / str(f1)).glob("*.jpg")) == [] if (isolated_upload_dir / str(f1)).exists() else True


def test_postgresql_concurrent_duplicate_image_upload(isolated_upload_dir):
    """Real PostgreSQL concurrency test verifying uq_soil_images_sha256 returns [201, 409]."""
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
    email = f"pg.img.{tag}@example.com"
    jpg_bytes = _make_soil_jpg(77)
    created_farmer_id = None
    try:
        with TestClient(app) as c:
            reg = c.post(
                "/api/auth/register",
                json={"full_name": "PG Img", "email": email, "password": "password123"},
            )
            created_farmer_id = reg.json()["farmer"]["id"]
            hdrs = {"Authorization": f"Bearer {reg.json()['access_token']}"}
            fid = c.post("/api/fields", json={"name": f"PG Img Plot {tag}"}, headers=hdrs).json()["id"]
            sid = c.post(
                "/api/soil-samples",
                json={"field_id": fid, "sample_id": f"SAMPLE_IMG_{tag}", "collection_linkage_id": f"LINK_IMG_{tag}"},
                headers=hdrs,
            ).json()["id"]

            barrier = threading.Barrier(2)

            def _upload():
                with TestClient(app) as wc:
                    barrier.wait(timeout=5)
                    return wc.post(
                        f"/api/fields/{fid}/images",
                        data={"soil_sample_id": str(sid), "photo_capture_stage": "pre_bagging_in_situ"},
                        files={"file": ("dup_pg.jpg", jpg_bytes, "image/jpeg")},
                        headers=hdrs,
                    )

            with ThreadPoolExecutor(max_workers=2) as pool:
                f_one = pool.submit(_upload)
                f_two = pool.submit(_upload)
                r1, r2 = f_one.result(), f_two.result()

            assert sorted([r1.status_code, r2.status_code]) == [201, 409]
            assert len(list((isolated_upload_dir / str(fid)).glob("*.jpg"))) == 1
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
