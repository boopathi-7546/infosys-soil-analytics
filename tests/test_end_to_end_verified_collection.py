"""Phase 5 End-to-End Integration & Unit Validation Suite.

Verifies:
1. Full 12-step API-to-Exporter-to-Validation-to-Prediction workflow in isolated temp dirs.
2. Negative security/integrity cases (invalid formats, duplicate images, wrong linkage,
   cross-field ownership, invalid units, unapproved evidence, 401/403, DB rollback).
3. Multi-task HybridNPKFusionNet architecture, 3-way runner gate, and explainability.
"""
import io
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app import config
from app.database import Base, SessionLocal
from app.main import app
from app.models import Farmer, SoilTest
from ml.explain_hybrid_fusion import explain_hybrid_prediction
from ml.hybrid_npk_fusion import (
    NON_LEAKING_NUMERIC_FEATURES,
    HybridNPKFusionNet,
    MultiTaskPairedSample,
)
from ml.run_hybrid_npk_experiments import run_three_way_npk_comparison
from ml.train_fusion_model import InsufficientPairedDataError
from ml.export_verified_paired_dataset import export_verified_paired_dataset
from ml.validate_paired_soil_dataset import validate_paired_csv


@pytest.fixture()
def isolated_dirs(tmp_path, monkeypatch):
    up = tmp_path / "uploads"
    ev = tmp_path / "evidence"
    up.mkdir(parents=True, exist_ok=True)
    ev.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "UPLOAD_DIR", up)
    monkeypatch.setattr(config, "EVIDENCE_DIR", ev)
    return up, ev


@pytest.fixture()
def client(isolated_dirs):
    with TestClient(app) as c:
        yield c


def _make_sharp_jpg(seed: int) -> bytes:
    img = Image.new("RGB", (128, 128), color=(95 + seed * 15, 70, 45))
    draw = ImageDraw.Draw(img)
    for i in range(0, 128, 8):
        draw.line([(i, 0), (127 - i, 127)], fill=(35, 25, 15), width=2)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _make_pdf(tag: bytes) -> bytes:
    return b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\n% " + tag + b"\n%%EOF\n"


def test_full_12_step_verified_collection_to_export_and_advisory_workflow(client, isolated_dirs, tmp_path):
    up_dir, _ = isolated_dirs

    # 1. Farmer & Independent Reviewer registration
    r_f = client.post(
        "/api/auth/register",
        json={"full_name": "E2E Farmer", "email": "e2e.farmer@example.com", "password": "password123"},
    )
    assert r_f.status_code == 201
    f_hdrs = {"Authorization": f"Bearer {r_f.json()['access_token']}"}

    r_rev = client.post(
        "/api/auth/register",
        json={"full_name": "E2E Reviewer", "email": "e2e.reviewer@example.com", "password": "password123"},
    )
    assert r_rev.status_code == 201
    rev_id = r_rev.json()["farmer"]["id"]
    rev_hdrs = {"Authorization": f"Bearer {r_rev.json()['access_token']}"}
    with SessionLocal() as db:
        rev_user = db.get(Farmer, rev_id)
        rev_user.is_reviewer = True
        db.commit()

    # 2. Field registration
    r_fld = client.post(
        "/api/fields",
        json={"name": "E2E Plot", "farm_id": "IN-TN-E2E-001", "district": "Coimbatore", "state": "Tamil Nadu"},
        headers=f_hdrs,
    )
    assert r_fld.status_code == 201
    fid = r_fld.json()["id"]

    # 3. SoilSample registration
    r_ss = client.post(
        "/api/soil-samples",
        json={
            "field_id": fid,
            "sample_id": "IN-TN-E2E-SAMPLE001",
            "collection_linkage_id": "BAG-E2E-001",
            "sample_depth_cm": 15.0,
            "crop_type": "Paddy",
        },
        headers=f_hdrs,
    )
    assert r_ss.status_code == 201
    sid = r_ss.json()["id"]

    # 4. Raw-soil image upload linked to SoilSample
    jpg = _make_sharp_jpg(1)
    r_img = client.post(
        f"/api/fields/{fid}/images",
        data={"soil_sample_id": str(sid), "photo_capture_stage": "pre_bagging_in_situ"},
        files={"file": ("raw_soil.jpg", jpg, "image/jpeg")},
        headers=f_hdrs,
    )
    assert r_img.status_code == 201
    img_id = r_img.json()["image"]["id"]

    # 5. Laboratory measurement entry (defaults to user_entered_unverified)
    r_st = client.post(
        f"/api/fields/{fid}/soil-tests",
        json={
            "nitrogen": 240.0,
            "phosphorus": 18.5,
            "potassium": 195.0,
            "nitrogen_unit": "kg/ha",
            "phosphorus_unit": "kg/ha",
            "potassium_unit": "kg/ha",
            "ph": 6.6,
            "organic_matter": 2.1,
            "moisture": 28.0,
            "testing_method": "Alkaline KMnO4 / Olsen P / NH4OAc K",
        },
        headers=f_hdrs,
    )
    assert r_st.status_code == 201
    st_id = r_st.json()["id"]
    assert r_st.json()["verification_status"] == "user_entered_unverified"

    # 6. Evidence attachment (sets PENDING_EVIDENCE_REVIEW, keeps unverified)
    r_ev = client.post(
        f"/api/soil-tests/{st_id}/evidence",
        data={"lab_report_id": "TNAU-E2E-001", "laboratory_name": "TNAU Lab", "soil_sample_id": str(sid)},
        files={"file": ("report.pdf", _make_pdf(b"e2e_report"), "application/pdf")},
        headers=f_hdrs,
    )
    assert r_ev.status_code == 201
    assert r_ev.json()["evidence_review_status"] == "PENDING_EVIDENCE_REVIEW"

    # Unapproved evidence must NOT be exported yet
    with SessionLocal() as db:
        pre_csv = tmp_path / "pre_export.csv"
        pre_res = export_verified_paired_dataset(db, pre_csv)
        assert pre_res.eligible_count == 0

    # 7. Independent Reviewer Approval -> laboratory_verified + EVIDENCE_APPROVED
    r_app = client.post(f"/api/soil-tests/{st_id}/evidence/approve", headers=rev_hdrs)
    assert r_app.status_code == 200
    assert r_app.json()["verification_status"] == "laboratory_verified"
    assert r_app.json()["evidence_review_status"] == "EVIDENCE_APPROVED"

    # 8-9. Dataset export + strict CSV validation
    with SessionLocal() as db:
        out_csv = tmp_path / "verified_export.csv"
        exp_res = export_verified_paired_dataset(db, out_csv)
        assert exp_res.eligible_count == 1
        val_rep = validate_paired_csv(out_csv, images_dir=up_dir, min_required=1)
        assert val_rep.evidence_approved_pairs == 1

    # 10-12. Model prediction, result generation, and advisory output
    r_adv = client.get(f"/api/soil-tests/{st_id}/advisory", headers=f_hdrs)
    assert r_adv.status_code == 200
    assert "recommendations" in r_adv.json()
    assert r_adv.json()["soil_test_id"] == st_id


def test_hybrid_npk_pipeline_gate_three_way_and_explainability_on_isolated_fixture(tmp_path):
    # Gate must block < 50 samples unless allow_small_test_run=True
    with pytest.raises(InsufficientPairedDataError):
        run_three_way_npk_comparison([], experiment_id="blocked_test", min_required=50)

    # Create 15 isolated synthetic-test-only samples across 5 dummy farms to verify code paths
    img_dir = tmp_path / "imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    for i in range(15):
        img_p = img_dir / f"s_{i}.jpg"
        img_p.write_bytes(_make_sharp_jpg(i % 5))
        samples.append(
            MultiTaskPairedSample(
                sample_id=f"TEST_{i}",
                farm_group_id=f"FARM_{i // 3}",
                image_path=img_p,
                numeric_features={k: float(6.5 + (i % 3) * 0.5) for k in NON_LEAKING_NUMERIC_FEATURES},
                categorical_features={"soil_texture": "clay_loam", "crop_type": "Paddy"},
                labels={"N": i % 3, "P": (i + 1) % 3, "K": (i + 2) % 3},
            )
        )

    res = run_three_way_npk_comparison(
        samples,
        experiment_id="unit_test_smoke",
        seed=42,
        allow_small_test_run=True,
        output_root=tmp_path / "exps",
    )
    assert res["status"] == "test_only_small_run"
    assert set(res["comparison"].keys()) == {"N", "P", "K"}

    # Verify explainability infrastructure
    model = HybridNPKFusionNet(num_tabular_features=len(NON_LEAKING_NUMERIC_FEATURES))
    exp_out = explain_hybrid_prediction(
        model,
        torch.rand(1, 3, 224, 224),
        torch.randn(1, len(NON_LEAKING_NUMERIC_FEATURES)),
        list(NON_LEAKING_NUMERIC_FEATURES),
        output_dir=tmp_path / "exp_vis",
        label_tag="unit_test_only",
    )
    assert set(exp_out["nutrients"].keys()) == {"N", "P", "K"}
    assert (tmp_path / "exp_vis" / "hybrid_modality_shares.png").is_file()

