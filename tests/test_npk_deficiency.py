"""Tests for the rule-based NPK nutrient deficiency classifier.

Tests cover:
- N/P/K individual deficiency, low, and adequate classification
- Multi-nutrient deficiency
- No deficiency (all nutrients adequate)
- pH note generation
- Organic matter note
- Crop-specific threshold overrides
- Boundary condition values
- API endpoint: 200 success, 401 without auth, 422 on invalid input
- Feature importance ordering
- Response structure and disclaimer presence
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.npk_deficiency import classify_npk_deficiency


# ---------------------------------------------------------------------------
# Pure service-level tests
# ---------------------------------------------------------------------------


class TestNPKDeficiencyService:
    """Direct unit tests for classify_npk_deficiency()."""

    def test_all_adequate(self):
        result = classify_npk_deficiency(nitrogen=50.0, phosphorus=25.0, potassium=200.0)
        assert result.deficiencies == []
        assert all(d.status == "ADEQUATE" for d in result.nutrient_details)
        assert "No major NPK deficiency" in result.overall_assessment

    def test_nitrogen_deficient(self):
        result = classify_npk_deficiency(nitrogen=10.0, phosphorus=25.0, potassium=200.0)
        assert "N_DEFICIENT" in result.deficiencies
        n_detail = next(d for d in result.nutrient_details if "Nitrogen" in d.nutrient)
        assert n_detail.status == "DEFICIENT"
        assert n_detail.value == 10.0

    def test_phosphorus_deficient(self):
        result = classify_npk_deficiency(nitrogen=50.0, phosphorus=5.0, potassium=200.0)
        assert "P_DEFICIENT" in result.deficiencies
        p_detail = next(d for d in result.nutrient_details if "Phosphorus" in d.nutrient)
        assert p_detail.status == "DEFICIENT"

    def test_potassium_deficient(self):
        result = classify_npk_deficiency(nitrogen=50.0, phosphorus=25.0, potassium=50.0)
        assert "K_DEFICIENT" in result.deficiencies
        k_detail = next(d for d in result.nutrient_details if "Potassium" in d.nutrient)
        assert k_detail.status == "DEFICIENT"

    def test_nitrogen_low(self):
        result = classify_npk_deficiency(nitrogen=25.0, phosphorus=25.0, potassium=200.0)
        # N=25 is between low_threshold (20) and medium_threshold (40) → LOW
        assert "N_LOW" in result.deficiencies
        n_detail = next(d for d in result.nutrient_details if "Nitrogen" in d.nutrient)
        assert n_detail.status == "LOW"

    def test_multiple_deficiencies(self):
        result = classify_npk_deficiency(nitrogen=5.0, phosphorus=3.0, potassium=200.0)
        assert "N_DEFICIENT" in result.deficiencies
        assert "P_DEFICIENT" in result.deficiencies
        assert "Multiple nutrient deficiencies" in result.overall_assessment

    def test_all_three_deficient(self):
        result = classify_npk_deficiency(nitrogen=5.0, phosphorus=3.0, potassium=50.0)
        assert len([d for d in result.deficiencies if "DEFICIENT" in d]) == 3

    def test_none_values_unknown(self):
        result = classify_npk_deficiency(nitrogen=None, phosphorus=None, potassium=None)
        assert all(d.status == "UNKNOWN" for d in result.nutrient_details)
        # With all UNKNOWN, no deficiency labels should be generated
        assert result.deficiencies == []

    def test_partial_none(self):
        result = classify_npk_deficiency(nitrogen=5.0, phosphorus=None, potassium=200.0)
        assert "N_DEFICIENT" in result.deficiencies
        p_detail = next(d for d in result.nutrient_details if "Phosphorus" in d.nutrient)
        assert p_detail.status == "UNKNOWN"

    def test_ph_note_very_acidic(self):
        result = classify_npk_deficiency(nitrogen=50.0, phosphorus=25.0, potassium=200.0, ph=4.5)
        assert result.ph_note is not None
        assert "acidic" in result.ph_note.lower()

    def test_ph_note_optimal(self):
        result = classify_npk_deficiency(nitrogen=50.0, phosphorus=25.0, potassium=200.0, ph=6.5)
        assert result.ph_note is not None
        assert "Optimal" in result.ph_note

    def test_ph_note_very_alkaline(self):
        result = classify_npk_deficiency(nitrogen=50.0, phosphorus=25.0, potassium=200.0, ph=9.0)
        assert result.ph_note is not None
        assert "alkaline" in result.ph_note.lower()

    def test_ph_none_no_note(self):
        result = classify_npk_deficiency(nitrogen=50.0, phosphorus=25.0, potassium=200.0, ph=None)
        assert result.ph_note is None

    def test_organic_matter_low(self):
        result = classify_npk_deficiency(nitrogen=50.0, phosphorus=25.0, potassium=200.0, organic_matter=0.5)
        assert "Organic matter" in result.overall_assessment

    def test_organic_matter_adequate(self):
        result = classify_npk_deficiency(nitrogen=50.0, phosphorus=25.0, potassium=200.0, organic_matter=3.5)
        # Should not mention organic matter concern
        assert "Organic matter" not in result.overall_assessment

    def test_crop_specific_maize(self):
        # Maize N threshold: low=30, medium=60; value=25 → DEFICIENT for maize but LOW for general (20/40)
        result = classify_npk_deficiency(nitrogen=25.0, phosphorus=25.0, potassium=200.0, crop_type="maize")
        n_detail = next(d for d in result.nutrient_details if "Nitrogen" in d.nutrient)
        assert n_detail.status == "DEFICIENT"

    def test_crop_specific_soybean_n_threshold(self):
        # Soybean N: low=15; value=16 → LOW for soybean
        result = classify_npk_deficiency(nitrogen=16.0, phosphorus=25.0, potassium=200.0, crop_type="soybean")
        n_detail = next(d for d in result.nutrient_details if "Nitrogen" in d.nutrient)
        assert n_detail.status in ("LOW", "ADEQUATE")  # 16 > 15 threshold

    def test_unrecognised_crop_uses_general(self):
        result_unknown = classify_npk_deficiency(nitrogen=50.0, phosphorus=25.0, potassium=200.0, crop_type="banana")
        result_none = classify_npk_deficiency(nitrogen=50.0, phosphorus=25.0, potassium=200.0, crop_type=None)
        # Same result since banana falls back to general thresholds
        assert result_unknown.deficiencies == result_none.deficiencies

    def test_model_maturity_is_rule_based(self):
        result = classify_npk_deficiency(nitrogen=50.0, phosphorus=25.0, potassium=200.0)
        assert result.model_maturity == "rule_based"

    def test_disclaimer_present(self):
        result = classify_npk_deficiency(nitrogen=50.0, phosphorus=25.0, potassium=200.0)
        assert len(result.disclaimer) > 50
        assert "NOT a substitute" in result.disclaimer

    def test_feature_importance_ordered_by_severity(self):
        result = classify_npk_deficiency(nitrogen=5.0, phosphorus=25.0, potassium=200.0)
        # N is DEFICIENT, so it should come first in feature_importance
        assert result.feature_importance[0].startswith("Nitrogen")

    def test_boundary_exactly_at_low_threshold(self):
        # nitrogen=20 exactly → not deficient (must be strictly less than 20)
        result = classify_npk_deficiency(nitrogen=20.0, phosphorus=25.0, potassium=200.0)
        n_detail = next(d for d in result.nutrient_details if "Nitrogen" in d.nutrient)
        assert n_detail.status in ("LOW", "ADEQUATE")  # 20 == threshold: depends on < vs <=

    def test_zero_nitrogen_deficient(self):
        result = classify_npk_deficiency(nitrogen=0.0, phosphorus=25.0, potassium=200.0)
        assert "N_DEFICIENT" in result.deficiencies

    def test_response_structure(self):
        result = classify_npk_deficiency(nitrogen=50.0, phosphorus=25.0, potassium=200.0)
        assert hasattr(result, "deficiencies")
        assert hasattr(result, "nutrient_details")
        assert hasattr(result, "ph_note")
        assert hasattr(result, "overall_assessment")
        assert hasattr(result, "model_maturity")
        assert hasattr(result, "disclaimer")
        assert hasattr(result, "feature_importance")
        assert len(result.nutrient_details) == 3


# ---------------------------------------------------------------------------
# API endpoint tests
# ---------------------------------------------------------------------------


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def farmer_token(client):
    """Register a test farmer and return a valid JWT token."""
    full_name = "NPK Test Farmer"
    password = "NpkPass!99"
    email = "npktest_farmer_x9z@example.com"
    # Register (ignore if already exists)
    client.post(
        "/api/auth/register",
        json={"full_name": full_name, "email": email, "password": password},
    )
    resp = client.post(
        "/api/auth/login",
        json={"email": email, "password": password},
    )
    assert resp.status_code == 200, f"Login failed: {resp.text}"
    return resp.json()["access_token"]


class TestNPKDeficiencyEndpoint:
    def test_predict_deficiency_success(self, client, farmer_token):
        resp = client.post(
            "/api/ml/predict-nutrient-deficiency",
            json={"nitrogen": 10.0, "phosphorus": 25.0, "potassium": 200.0},
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert "N_DEFICIENT" in body["deficiencies"]
        assert body["model_maturity"] == "rule_based"
        assert len(body["disclaimer"]) > 50

    def test_predict_deficiency_all_adequate(self, client, farmer_token):
        resp = client.post(
            "/api/ml/predict-nutrient-deficiency",
            json={"nitrogen": 60.0, "phosphorus": 30.0, "potassium": 200.0},
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert resp.status_code == 200
        assert resp.json()["deficiencies"] == []

    def test_predict_deficiency_with_ph_and_om(self, client, farmer_token):
        resp = client.post(
            "/api/ml/predict-nutrient-deficiency",
            json={"nitrogen": 10.0, "phosphorus": 5.0, "potassium": 200.0, "ph": 4.5, "organic_matter": 0.5},
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["ph_note"] is not None
        assert "acidic" in body["ph_note"].lower()
        assert "Organic matter" in body["overall_assessment"]

    def test_predict_deficiency_with_crop_type(self, client, farmer_token):
        resp = client.post(
            "/api/ml/predict-nutrient-deficiency",
            json={"nitrogen": 10.0, "phosphorus": 25.0, "potassium": 200.0, "crop_type": "maize"},
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert resp.status_code == 200
        body = resp.json()
        # Maize N threshold (30 mg/kg) is higher → 10 should be DEFICIENT
        assert "N_DEFICIENT" in body["deficiencies"]

    def test_predict_deficiency_all_null(self, client, farmer_token):
        resp = client.post(
            "/api/ml/predict-nutrient-deficiency",
            json={"nitrogen": None, "phosphorus": None, "potassium": None},
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert resp.status_code == 200
        assert resp.json()["deficiencies"] == []

    def test_predict_deficiency_requires_auth(self, client):
        resp = client.post(
            "/api/ml/predict-nutrient-deficiency",
            json={"nitrogen": 10.0, "phosphorus": 5.0, "potassium": 50.0},
        )
        assert resp.status_code == 401

    def test_predict_deficiency_invalid_negative_nitrogen(self, client, farmer_token):
        resp = client.post(
            "/api/ml/predict-nutrient-deficiency",
            json={"nitrogen": -1.0, "phosphorus": 25.0, "potassium": 200.0},
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert resp.status_code == 422

    def test_predict_deficiency_invalid_ph(self, client, farmer_token):
        resp = client.post(
            "/api/ml/predict-nutrient-deficiency",
            json={"nitrogen": 50.0, "ph": 20.0},
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert resp.status_code == 422

    def test_nutrient_details_structure(self, client, farmer_token):
        resp = client.post(
            "/api/ml/predict-nutrient-deficiency",
            json={"nitrogen": 50.0, "phosphorus": 25.0, "potassium": 200.0},
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert resp.status_code == 200
        details = resp.json()["nutrient_details"]
        assert len(details) == 3
        for d in details:
            assert "nutrient" in d
            assert "status" in d
            assert "threshold_low" in d
            assert "citation" in d

    def test_feature_importance_in_response(self, client, farmer_token):
        resp = client.post(
            "/api/ml/predict-nutrient-deficiency",
            json={"nitrogen": 5.0, "phosphorus": 3.0, "potassium": 200.0},
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert isinstance(body["feature_importance"], list)
        assert len(body["feature_importance"]) >= 1


# ---------------------------------------------------------------------------
# XGBoost NPK Deficiency + SHAP tests
# ---------------------------------------------------------------------------


class TestNPKDeficiencyXGBoost:
    def test_xgb_models_available(self):
        from app.services.npk_xgboost import is_xgb_npk_available

        assert is_xgb_npk_available() is True

    def test_xgb_service_predictions_and_shap(self):
        from app.services.npk_xgboost import predict_npk_deficiency_xgboost

        out = predict_npk_deficiency_xgboost(
            ph=6.8,
            organic_carbon=1.1,
            nitrogen_pct=0.11,
            phosphorus_ppm=7.0,
            potassium_ppm=65.0,
            cec=12.0,
            sand=65.0,
            silt=25.0,
            clay=10.0,
            soil_type="Sandy loam",
            crop_type="maize",
        )
        assert out["model_maturity"] == "experimental_ml"
        assert set(out["predictions"].keys()) == {"N", "P", "K"}
        for nut in ("N", "P", "K"):
            p = out["predictions"][nut]
            assert p["predicted_category"] in ("Low", "Medium", "High")
            assert 0.0 <= p["confidence"] <= 1.0
            assert abs(sum(p["probabilities"].values()) - 1.0) < 1e-2
            assert isinstance(p["top_shap_factors"], list)
            assert len(p["top_shap_factors"]) >= 1

    def test_xgb_low_vs_high_toc_changes_n_prediction(self):
        from app.services.npk_xgboost import predict_npk_deficiency_xgboost

        low_oc = predict_npk_deficiency_xgboost(ph=6.5, organic_carbon=0.6, sand=70.0, clay=8.0, cec=8.0)
        high_oc = predict_npk_deficiency_xgboost(ph=6.8, organic_carbon=3.5, sand=20.0, clay=35.0, cec=26.0)
        assert low_oc["predictions"]["N"]["predicted_category"] == "Low"
        assert high_oc["predictions"]["N"]["predicted_category"] == "High"

    def test_xgb_endpoint_requires_auth(self, client):
        resp = client.post(
            "/api/ml/predict-nutrient-deficiency-xgb",
            json={"ph": 6.5, "organic_matter": 2.5},
        )
        assert resp.status_code == 401

    def test_xgb_endpoint_success_with_missing_optional_fields(self, client, farmer_token):
        resp = client.post(
            "/api/ml/predict-nutrient-deficiency-xgb",
            json={"ph": 6.5, "organic_matter": 2.2, "crop_type": "soybean"},
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["model_maturity"] == "experimental_ml"
        assert "Ontario Topsoil" in body["dataset_provenance"]
        assert set(body["predictions"].keys()) == {"N", "P", "K"}
        for nut in ("N", "P", "K"):
            assert len(body["predictions"][nut]["top_shap_factors"]) >= 1

    def test_xgb_endpoint_invalid_inputs_422(self, client, farmer_token):
        resp = client.post(
            "/api/ml/predict-nutrient-deficiency-xgb",
            json={"ph": 22.0, "nitrogen_pct": -1.0},
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert resp.status_code == 422

    def test_xgb_missing_toc_ph_emits_warnings(self, client, farmer_token):
        resp = client.post(
            "/api/ml/predict-nutrient-deficiency-xgb",
            json={"crop_type": "maize"},
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["warnings"]) >= 2
        assert any("Organic carbon" in w for w in body["warnings"])
        assert any("Soil pH" in w for w in body["warnings"])

    def test_rule_based_rejects_unsupported_unit_422(self, client, farmer_token):
        resp = client.post(
            "/api/ml/predict-nutrient-deficiency",
            json={"nitrogen": 120.0, "phosphorus": 15.0, "potassium": 150.0, "unit": "kg/ha"},
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert resp.status_code == 422

    def test_rule_based_accepts_ppm_unit(self, client, farmer_token):
        resp = client.post(
            "/api/ml/predict-nutrient-deficiency",
            json={"nitrogen": 10.0, "phosphorus": 25.0, "potassium": 200.0, "unit": "ppm"},
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert resp.status_code == 200
        assert "N_DEFICIENT" in resp.json()["deficiencies"]

    def test_xgb_rejects_unsupported_unit_system_422(self, client, farmer_token):
        resp = client.post(
            "/api/ml/predict-nutrient-deficiency-xgb",
            json={"ph": 6.5, "organic_carbon": 1.5, "unit_system": "kg/ha"},
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert resp.status_code == 422

    def test_xgb_rejects_inconsistent_texture_sum_422(self, client, farmer_token):
        resp = client.post(
            "/api/ml/predict-nutrient-deficiency-xgb",
            json={"ph": 6.5, "sand": 50.0, "silt": 50.0, "clay": 50.0},
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert resp.status_code == 422

    def test_xgb_rejects_oc_greater_than_om_422(self, client, farmer_token):
        resp = client.post(
            "/api/ml/predict-nutrient-deficiency-xgb",
            json={"ph": 6.5, "organic_carbon": 4.0, "organic_matter": 2.0},
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert resp.status_code == 422

    def test_xgb_missing_region_not_treated_as_ontario(self, client, farmer_token):
        resp = client.post(
            "/api/ml/predict-nutrient-deficiency-xgb",
            json={"ph": 6.8, "organic_carbon": 2.1},
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert any("region not provided" in w.lower() for w in body["warnings"])
        assert all(body["predictions"][n]["uncertain"] is True for n in ("N", "P", "K"))

    def test_xgb_unfamiliar_region_india_flagged_uncertain(self, client, farmer_token):
        resp = client.post(
            "/api/ml/predict-nutrient-deficiency-xgb",
            json={"ph": 7.2, "organic_carbon": 0.4, "region": "India"},
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert any("unfamiliar region" in w.lower() for w in body["warnings"])
        assert all(body["predictions"][n]["uncertain"] is True for n in ("N", "P", "K"))

    def test_xgb_out_of_domain_value_flagged_uncertain(self, client, farmer_token):
        resp = client.post(
            "/api/ml/predict-nutrient-deficiency-xgb",
            json={"ph": 6.8, "organic_carbon": 2.1, "phosphorus_ppm": 500.0, "region": "Ontario, Canada"},
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert any("out-of-domain" in w.lower() for w in body["warnings"])
        assert all(body["predictions"][n]["uncertain"] is True for n in ("N", "P", "K"))

    def test_xgb_ontario_in_domain_no_region_warning(self, client, farmer_token):
        resp = client.post(
            "/api/ml/predict-nutrient-deficiency-xgb",
            json={"ph": 6.8, "organic_carbon": 2.1, "region": "Ontario, Canada"},
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert not any("region" in w.lower() for w in body["warnings"])
        assert not any("out-of-domain" in w.lower() for w in body["warnings"])

    def test_dashboard_places_npk_diagnosis_between_lab_and_shap(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        html = resp.text
        pos_lab = html.index("Validated Lab Data")
        pos_npk = html.index("npkDeficiencyDiagnosisBox")
        pos_shap = html.index("shapNutrientMlBox")
        assert pos_lab < pos_npk < pos_shap
        assert "/api/ml/predict-nutrient-deficiency" in html

    def test_soil_test_to_npk_deficiency_integration(self, client, farmer_token):
        f_resp = client.post(
            "/api/fields",
            json={"name": "NPK UI Integration Field", "location": "Test", "area_hectares": 1.0},
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert f_resp.status_code == 201
        field_id = f_resp.json()["id"]

        st_resp = client.post(
            f"/api/fields/{field_id}/soil-tests",
            json={
                "nitrogen": 12.0,
                "phosphorus": 25.0,
                "potassium": 80.0,
                "nitrogen_unit": "mg/kg",
                "phosphorus_unit": "mg/kg",
                "potassium_unit": "mg/kg",
                "ph": 6.5,
                "organic_matter": 2.1,
                "moisture": 30.0,
            },
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert st_resp.status_code == 201, st_resp.text
        st = st_resp.json()

        diag = client.post(
            "/api/ml/predict-nutrient-deficiency",
            json={
                "nitrogen": st["nitrogen"],
                "phosphorus": st["phosphorus"],
                "potassium": st["potassium"],
                "ph": st["ph"],
                "organic_matter": st["organic_matter"],
                "unit": st["nitrogen_unit"],
            },
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert diag.status_code == 200
        body = diag.json()
        assert "N_DEFICIENT" in body["deficiencies"]
        assert "K_DEFICIENT" in body["deficiencies"]
        statuses = {d["nutrient"]: d["status"] for d in body["nutrient_details"]}
        assert statuses["Nitrogen (N)"] == "DEFICIENT"
        assert statuses["Phosphorus (P)"] == "ADEQUATE"
        assert statuses["Potassium (K)"] == "DEFICIENT"

    def test_soil_test_persists_npk_diagnosis_and_history_returns_it(self, client, farmer_token):
        from app.database import SessionLocal
        from app.models import AnalysisResult

        f_resp = client.post(
            "/api/fields",
            json={"name": "NPK History Persistence Field", "location": "Test", "area_hectares": 2.0},
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert f_resp.status_code == 201
        field_id = f_resp.json()["id"]

        # 1. Submit mg/kg soil test -> diagnosis automatically persisted
        st_resp = client.post(
            f"/api/fields/{field_id}/soil-tests",
            json={
                "nitrogen": 10.0,
                "phosphorus": 25.0,
                "potassium": 60.0,
                "nitrogen_unit": "mg/kg",
                "phosphorus_unit": "mg/kg",
                "potassium_unit": "mg/kg",
                "ph": 6.4,
                "organic_matter": 2.0,
                "moisture": 35.0,
            },
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert st_resp.status_code == 201, st_resp.text
        created = st_resp.json()
        test_id = created["id"]
        assert created["npk_deficiency_diagnosis"] is not None
        assert created["npk_deficiency_diagnosis"]["soil_test_id"] == test_id
        assert "N_DEFICIENT" in created["npk_deficiency_diagnosis"]["deficiencies"]
        assert "K_DEFICIENT" in created["npk_deficiency_diagnosis"]["deficiencies"]

        # 2. Historical GET returns the exact saved diagnosis without creating duplicate AnalysisResult rows
        with SessionLocal() as db:
            before_count = db.query(AnalysisResult).filter(AnalysisResult.soil_test_id == test_id).count()
        assert before_count == 1

        hist_detail = client.get(
            f"/api/soil-tests/{test_id}",
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert hist_detail.status_code == 200
        assert hist_detail.json()["npk_deficiency_diagnosis"] == created["npk_deficiency_diagnosis"]

        hist_list = client.get(
            "/api/soil-tests",
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert hist_list.status_code == 200
        matched = next(item for item in hist_list.json() if item["id"] == test_id)
        assert matched["npk_deficiency_diagnosis"] == created["npk_deficiency_diagnosis"]

        with SessionLocal() as db:
            after_count = db.query(AnalysisResult).filter(AnalysisResult.soil_test_id == test_id).count()
        assert after_count == before_count

        # 3. kg/ha soil test does NOT fabricate/persist a mg/kg diagnosis
        kgha_resp = client.post(
            f"/api/fields/{field_id}/soil-tests",
            json={
                "nitrogen": 280.0,
                "phosphorus": 40.0,
                "potassium": 250.0,
                "nitrogen_unit": "kg/ha",
                "phosphorus_unit": "kg/ha",
                "potassium_unit": "kg/ha",
                "ph": 6.8,
                "organic_matter": 2.5,
                "moisture": 40.0,
            },
            headers={"Authorization": f"Bearer {farmer_token}"},
        )
        assert kgha_resp.status_code == 201
        kgha_test = kgha_resp.json()
        assert kgha_test["npk_deficiency_diagnosis"] is None

        # 4. Farmer isolation: another farmer cannot read Farmer A's test or attach diagnosis to it
        other_email = "other_npk_hist@example.com"
        client.post(
            "/api/auth/register",
            json={"full_name": "Other Farmer", "email": other_email, "password": "OtherPass!99"},
        )
        other_login = client.post(
            "/api/auth/login",
            json={"email": other_email, "password": "OtherPass!99"},
        )
        other_token = other_login.json()["access_token"]

        assert client.get(
            f"/api/soil-tests/{test_id}",
            headers={"Authorization": f"Bearer {other_token}"},
        ).status_code == 404

        assert client.post(
            "/api/ml/predict-nutrient-deficiency",
            json={"nitrogen": 10.0, "phosphorus": 25.0, "potassium": 200.0, "unit": "mg/kg", "soil_test_id": test_id},
            headers={"Authorization": f"Bearer {other_token}"},
        ).status_code == 404

    def test_history_modal_places_npk_diagnosis_between_primary_and_extended(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        html = resp.text
        pos_primary = html.index("Primary Soil Chemical Parameters")
        pos_hist_npk = html.index("soilHistoryNpkDiagnosisBox")
        pos_extended = html.index("Extended Analytical Metadata & Optional Parameters")
        assert pos_primary < pos_hist_npk < pos_extended
        assert "NPK deficiency diagnosis was not recorded for this test." in html
