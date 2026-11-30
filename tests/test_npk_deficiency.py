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
