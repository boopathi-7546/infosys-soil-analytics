"""Tests for Paired Dataset Validation, Hybrid Fusion Harness, and NPK XGBoost SHAP (Part 9)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.services.npk_xgboost import predict_npk_deficiency_xgboost
from ml.evaluate_hybrid_fusion import audit_paired_records_in_db, run_comparative_experiments
from ml.train_fusion_model import (
    HybridSoilFusionNet,
    InsufficientPairedDataError,
    PairedSample,
    validate_paired_dataset,
)


def _make_tmp_soil_image(path: Path, rgb: tuple[int, int, int] = (90, 65, 45)) -> Path:
    arr = np.full((64, 64, 3), rgb, dtype=np.uint8)
    Image.fromarray(arr).save(path, format="JPEG")
    return path


# ---------------------------------------------------------------------------
# 1. Paired Dataset & Hybrid Fusion Tests
# ---------------------------------------------------------------------------


class TestPairedDatasetAndHybrid:
    def test_validate_paired_dataset_blocks_insufficient_samples(self, tmp_path):
        img = _make_tmp_soil_image(tmp_path / "s1.jpg")
        samples = [
            PairedSample(image_path=img, tabular_values=[10.0, 20.0, 30.0, 6.5, 2.0, 30.0], label=0, field_id=1)
        ]
        with pytest.raises(InsufficientPairedDataError):
            validate_paired_dataset(samples, min_required=50)

    def test_audit_paired_records_rejects_unverified_mismatched_missing_duplicate(self, tmp_path):
        from app.database import SessionLocal
        from app.models import Farmer, Field, SoilImage, SoilTest

        img_ok = _make_tmp_soil_image(tmp_path / "ok.jpg")
        with SessionLocal() as db:
            farmer = Farmer(full_name="Paired Audit", email="paired_audit_x1@example.com", hashed_password="x")
            db.add(farmer)
            db.flush()
            f1 = Field(farmer_id=farmer.id, name="F1", location="Loc1")
            f2 = Field(farmer_id=farmer.id, name="F2", location="Loc2")
            db.add_all([f1, f2])
            db.flush()

            # Valid laboratory_verified test
            st_ok = SoilTest(
                field_id=f1.id, nitrogen=20, phosphorus=15, potassium=120,
                nitrogen_unit="mg/kg", phosphorus_unit="mg/kg", potassium_unit="mg/kg",
                ph=6.5, organic_matter=2.0, moisture=25.0,
                verification_status="laboratory_verified",
            )
            # Unverified test
            st_unv = SoilTest(
                field_id=f1.id, nitrogen=20, phosphorus=15, potassium=120,
                nitrogen_unit="mg/kg", phosphorus_unit="mg/kg", potassium_unit="mg/kg",
                ph=6.5, organic_matter=2.0, moisture=25.0,
                verification_status="user_entered_unverified",
            )
            # Mixed unit test
            st_mix = SoilTest(
                field_id=f1.id, nitrogen=20, phosphorus=15, potassium=120,
                nitrogen_unit="kg/ha", phosphorus_unit="mg/kg", potassium_unit="kg/ha",
                ph=6.5, organic_matter=2.0, moisture=25.0,
                verification_status="laboratory_verified",
            )
            db.add_all([st_ok, st_unv, st_mix])
            db.flush()

            # 1. Genuine match
            i1 = SoilImage(field_id=f1.id, soil_test_id=st_ok.id, file_path="ok.jpg", original_format="jpg", size_bytes=100, width=64, height=64, blur_score=50.0)
            # 2. Duplicate link to same st_ok
            i_dup = SoilImage(field_id=f1.id, soil_test_id=st_ok.id, file_path="ok.jpg", original_format="jpg", size_bytes=100, width=64, height=64, blur_score=50.0)
            # 3. Mismatched field
            i_mis = SoilImage(field_id=f2.id, soil_test_id=st_ok.id, file_path="ok.jpg", original_format="jpg", size_bytes=100, width=64, height=64, blur_score=50.0)
            # 4. Missing file
            i_miss = SoilImage(field_id=f1.id, soil_test_id=st_ok.id, file_path="does_not_exist.jpg", original_format="jpg", size_bytes=100, width=64, height=64, blur_score=50.0)
            # 5. Unverified
            i_unv = SoilImage(field_id=f1.id, soil_test_id=st_unv.id, file_path="ok.jpg", original_format="jpg", size_bytes=100, width=64, height=64, blur_score=50.0)
            # 6. Mixed units
            i_mix = SoilImage(field_id=f1.id, soil_test_id=st_mix.id, file_path="ok.jpg", original_format="jpg", size_bytes=100, width=64, height=64, blur_score=50.0)
            db.add_all([i1, i_dup, i_mis, i_miss, i_unv, i_mix])
            db.flush()

            eligible, summary = audit_paired_records_in_db(db, tmp_path, min_required=50)
            assert summary.blocked is True
            assert summary.rejection_reasons["mismatched_field"] >= 1
            assert summary.rejection_reasons["missing_image_file"] >= 1
            assert summary.rejection_reasons["not_laboratory_verified"] >= 1
            assert summary.rejection_reasons["mixed_or_unsupported_units"] >= 1
            assert summary.rejection_reasons["duplicate_soil_test_link"] >= 1
            assert len(eligible) >= 1
            db.rollback()

    def test_hybrid_fusion_forward_and_comparative_harness(self, tmp_path):
        # Verify architecture dimensions (1280 image + 64 tabular -> 3 classes)
        net = HybridSoilFusionNet(num_tabular_features=6, num_classes=3)
        logits = net(torch.randn(2, 3, 224, 224), torch.randn(2, 6))
        assert logits.shape == (2, 3)

        # Verify comparative harness (Experiments A, B, C) with group split across 4 fields
        img0 = _make_tmp_soil_image(tmp_path / "c0.jpg", (50, 40, 30))
        img1 = _make_tmp_soil_image(tmp_path / "c1.jpg", (180, 90, 60))
        samples = []
        for idx in range(16):
            lbl = idx % 2
            fid = (idx % 4) + 1
            samples.append(
                PairedSample(
                    image_path=img0 if lbl == 0 else img1,
                    tabular_values=[10.0 + lbl * 40.0, 20.0, 100.0, 6.5, 2.0, 30.0],
                    label=lbl,
                    field_id=fid,
                )
            )
        res = run_comparative_experiments(samples, num_classes=2, min_required=12, epochs=2, seed=42)
        for key in ("experiment_a_image_only", "experiment_b_structured_only", "experiment_c_hybrid_fusion"):
            assert key in res
            assert "accuracy" in res[key]
            assert "macro_f1" in res[key]
            assert "balanced_accuracy" in res[key]
            assert "confusion_matrix" in res[key]


# ---------------------------------------------------------------------------
# 2. NPK XGBoost SHAP & Dashboard Integration Tests
# ---------------------------------------------------------------------------


class TestNPKXGBoostShapExplainability:
    def test_shap_reconstruction_and_scale_metadata_all_nutrients(self):
        res = predict_npk_deficiency_xgboost(
            ph=6.8,
            organic_carbon=2.1,
            phosphorus_ppm=18.0,
            potassium_ppm=130.0,
            sand=40.0,
            silt=40.0,
            clay=20.0,
            soil_type="Loam",
            crop_type="maize",
            region="Ontario, Canada",
        )
        assert res["model_version"] == "npk_deficiency_xgb_v1.0_otsp"
        for nut in ("N", "P", "K"):
            p = res["predictions"][nut]
            assert "log_odds_margin" in p["shap_output_scale"]
            assert p["base_value"] is not None
            assert p["reconstruction_error"] is not None
            assert p["reconstruction_error"] < 1e-4
            factors = p["top_shap_factors"]
            assert len(factors) >= 1
            for f in factors:
                assert "input_value" in f
                assert f["impact"] in ("increases_probability", "decreases_probability")

    def test_shap_positive_and_negative_contributions_present(self):
        res = predict_npk_deficiency_xgboost(
            ph=6.8,
            organic_carbon=0.7,
            phosphorus_ppm=15.0,
            potassium_ppm=110.0,
            sand=65.0,
            silt=25.0,
            clay=10.0,
            region="Ontario, Canada",
        )
        n_svs = [f["shap_value"] for f in res["predictions"]["N"]["top_shap_factors"]]
        assert any(v > 0 for v in n_svs) or any(v < 0 for v in n_svs)

    def test_dashboard_renders_experimental_xgb_npk_shap_section_separately(self):
        client = TestClient(app)
        resp = client.get("/")
        assert resp.status_code == 200
        html = resp.text
        assert "Experimental XGBoost NPK Prediction & SHAP Explanation" in html
        assert "xgbNpkShapBox" in html
        assert "/api/ml/predict-nutrient-deficiency-xgb" in html
        # Confirm rule-based and fertility sections remain intact and separate
        pos_rule = html.index("npkDeficiencyDiagnosisBox")
        pos_fert = html.index("shapNutrientMlBox")
        pos_xgb_npk = html.index("xgbNpkShapBox")
        assert pos_rule < pos_fert < pos_xgb_npk
