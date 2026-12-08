"""Tests for unified POST /api/analyze and deterministic late-fusion service."""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def _register_farmer(client: TestClient, name: str, email: str, password: str = "password123") -> dict:
    res = client.post("/api/auth/register", json={"full_name": name, "email": email, "password": password})
    if res.status_code == 400 and "Email already registered" in res.text:
        login = client.post("/api/auth/login", json={"email": email, "password": password})
        token = login.json()["access_token"]
    else:
        assert res.status_code == 201, res.text
        token = res.json()["access_token"]
    return {"headers": {"Authorization": f"Bearer {token}"}}


def _make_jpeg_bytes(seed: int = 77) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(40, 210, size=(224, 224, 3), dtype="uint8")
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    return buf.getvalue()


def test_analyze_requires_auth_and_nonempty_input(client):
    res_unauth = client.post("/api/analyze", json={"ph": 6.5})
    assert res_unauth.status_code == 401

    farmer = _register_farmer(client, "Analyze Auth", "analyze.auth@example.com")
    res_empty = client.post("/api/analyze", json={}, headers=farmer["headers"])
    assert res_empty.status_code == 422


def test_analyze_cnn_only_and_idor_protection(client):
    farmer_a = _register_farmer(client, "Analyze A", "analyze.a@example.com")
    farmer_b = _register_farmer(client, "Analyze B", "analyze.b@example.com")

    field_id = client.post("/api/fields", json={"name": "Analyze Plot"}, headers=farmer_a["headers"]).json()["id"]
    img_id = client.post(
        f"/api/fields/{field_id}/images",
        files={"file": ("soil.jpg", _make_jpeg_bytes(11), "image/jpeg")},
        headers=farmer_a["headers"],
    ).json()["image"]["id"]

    # Farmer B cannot analyze Farmer A's image
    res_idor = client.post("/api/analyze", json={"image_id": img_id}, headers=farmer_b["headers"])
    assert res_idor.status_code == 404

    # Farmer A runs CNN-only analysis
    res = client.post("/api/analyze", json={"image_id": img_id}, headers=farmer_a["headers"])
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["fusion_mode"] == "cnn_only"
    assert data["hybrid_neural_fusion_status"] == "architecture_ready_untrained"
    assert data["cnn_prediction"] is not None
    assert data["soil_health"] is None
    assert "never fabricates" in data["late_fusion"]["cross_modal_notes"][0]


def test_analyze_tabular_only_and_late_fusion_combined(client):
    farmer = _register_farmer(client, "Analyze Fusion", "analyze.fusion@example.com")
    field_id = client.post("/api/fields", json={"name": "Fusion Plot"}, headers=farmer["headers"]).json()["id"]
    img_id = client.post(
        f"/api/fields/{field_id}/images",
        files={"file": ("soil_fusion.jpg", _make_jpeg_bytes(22), "image/jpeg")},
        headers=farmer["headers"],
    ).json()["image"]["id"]
    st_id = client.post(
        f"/api/fields/{field_id}/soil-tests",
        json={
            "nitrogen": 45.0,
            "phosphorus": 18.0,
            "potassium": 160.0,
            "ph": 6.4,
            "organic_matter": 1.2,
            "moisture": 28.0,
            "crop_type": "Rice",
        },
        headers=farmer["headers"],
    ).json()["id"]

    # Tabular-only via inline parameters (partial chemistry -> no fabricated health_score, XGBoost still runs)
    res_partial = client.post(
        "/api/analyze",
        json={"nitrogen": 45.0, "phosphorus": 18.0, "potassium": 160.0, "ph": 6.4},
        headers=farmer["headers"],
    )
    assert res_partial.status_code == 200, res_partial.text
    assert res_partial.json()["fusion_mode"] == "tabular_only"
    assert res_partial.json()["soil_health"] is None
    assert res_partial.json()["npk_xgboost"] is not None

    # Tabular-only with full chemistry -> computes health_score + advisory
    res_tab = client.post(
        "/api/analyze",
        json={"nitrogen": 45.0, "phosphorus": 18.0, "potassium": 160.0, "ph": 6.4, "organic_matter": 1.2, "moisture": 28.0},
        headers=farmer["headers"],
    )
    assert res_tab.status_code == 200, res_tab.text
    assert res_tab.json()["fusion_mode"] == "tabular_only"
    assert res_tab.json()["soil_health"]["health_score"] is not None

    # Combined late fusion (image_id + soil_test_id)
    res_both = client.post(
        "/api/analyze",
        json={"image_id": img_id, "soil_test_id": st_id, "region": "Tamil Nadu"},
        headers=farmer["headers"],
    )
    assert res_both.status_code == 200, res_both.text
    both = res_both.json()
    assert both["fusion_mode"] == "late_fusion_rule_based"
    assert both["cnn_prediction"] is not None
    assert both["soil_health"] is not None
    assert both["late_fusion"]["visual_soil_type"] == both["cnn_prediction"]["predicted_soil_type"]
    assert both["late_fusion"]["tabular_health_score"] == both["soil_health"]["health_score"]
    assert both["hybrid_neural_fusion_status"] == "architecture_ready_untrained"


def test_late_fusion_registered_in_capabilities_and_registry(client):
    cap = client.get("/api/cnn/capabilities").json()
    assert "late_fusion" in cap["active_features"]
    assert cap["active_features"]["late_fusion"]["endpoint"] == "/api/analyze"
    assert "hybrid_fusion_model" in cap["blocked_features"]

    reg = client.get("/api/ml/registry").json()["models"]
    assert reg["late_fusion"]["status"] == "active_rule_based"
    assert reg["hybrid_fusion"]["status"] == "architecture_ready_untrained"


@pytest.mark.parametrize(
    "sand,silt,clay,expected",
    [
        (92.0, 5.0, 3.0, "sand"),
        (82.0, 12.0, 6.0, "loamy_sand"),
        (65.0, 22.0, 13.0, "sandy_loam"),
        (40.0, 40.0, 20.0, "loam"),
        (20.0, 65.0, 15.0, "silt_loam"),
        (5.0, 88.0, 7.0, "silt"),
        (55.0, 18.0, 27.0, "sandy_clay_loam"),
        (32.0, 35.0, 33.0, "clay_loam"),
        (10.0, 57.0, 33.0, "silty_clay_loam"),
        (52.0, 8.0, 40.0, "sandy_clay"),
        (8.0, 46.0, 46.0, "silty_clay"),
        (20.0, 25.0, 55.0, "clay"),
    ],
)
def test_usda_texture_triangle_boundaries(sand, silt, clay, expected):
    from app.services.analysis import classify_usda_texture

    assert classify_usda_texture(sand, silt, clay) == expected


def test_usda_texture_triangle_rejects_invalid_sum():
    from app.services.analysis import AnalysisInputError, classify_usda_texture

    with pytest.raises(AnalysisInputError):
        classify_usda_texture(50.0, 50.0, 50.0)


def test_consistency_checks_and_uncertainty_propagation(monkeypatch):
    from app.services.analysis import _build_consistency_checks
    from types import SimpleNamespace

    # Missing texture -> not_checked
    c_missing = _build_consistency_checks({"predicted_soil_type": "sandy_soil"}, None, None, None, None)
    assert c_missing["texture_triangle"]["status"] == "not_checked"
    assert c_missing["soil_type_ph_moisture"]["status"] == "not_checked"

    # Sandy CNN + high clay -> inconsistent
    c_clay = _build_consistency_checks({"predicted_soil_type": "sandy_soil"}, None, 20.0, 25.0, 55.0)
    assert c_clay["texture_triangle"]["status"] == "inconsistent"
    assert c_clay["texture_triangle"]["usda_texture"] == "clay"

    # Laterite + alkaline pH -> inconsistent
    c_ph = _build_consistency_checks({"predicted_soil_type": "laterite_soil"}, SimpleNamespace(ph=8.1, moisture=None), None, None, None)
    assert c_ph["soil_type_ph_moisture"]["status"] == "inconsistent"

    # Black soil + acidic pH -> inconsistent
    c_black = _build_consistency_checks({"predicted_soil_type": "black_soil"}, SimpleNamespace(ph=4.9, moisture=None), None, None, None)
    assert c_black["soil_type_ph_moisture"]["status"] == "inconsistent"

    # Sandy soil + high moisture -> inconsistent
    c_moist = _build_consistency_checks({"predicted_soil_type": "sandy_soil"}, SimpleNamespace(ph=6.5, moisture=72.0), None, None, None)
    assert c_moist["soil_type_ph_moisture"]["status"] == "inconsistent"


def test_analyze_uncertain_flag_propagates_low_cnn_confidence_and_inconsistency(client, monkeypatch):
    farmer = _register_farmer(client, "Uncertain Farmer", "uncertain.f@example.com")
    field_id = client.post("/api/fields", json={"name": "Uncertain Plot"}, headers=farmer["headers"]).json()["id"]
    img_id = client.post(
        f"/api/fields/{field_id}/images",
        files={"file": ("soil_u.jpg", _make_jpeg_bytes(33), "image/jpeg")},
        headers=farmer["headers"],
    ).json()["image"]["id"]

    # Force low CNN confidence via mocked classifier
    class _FakeClassifier:
        def predict(self, _raw):
            return {
                "predicted_soil_type": "sandy_soil",
                "confidence": 0.42,
                "confidence_percentage": 42.0,
                "probabilities": {"sandy_soil": 0.42},
                "model_version": "test",
                "best_epoch": 1,
            }

    monkeypatch.setattr("app.services.analysis.get_soil_classifier", lambda: _FakeClassifier())
    res = client.post(
        "/api/analyze",
        json={"image_id": img_id, "sand_pct": 20.0, "silt_pct": 25.0, "clay_pct": 55.0},
        headers=farmer["headers"],
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["uncertain"] is True
    assert body["consistency"]["texture_triangle"]["status"] == "inconsistent"
    assert body["consistency"]["texture_triangle"]["usda_texture"] == "clay"
