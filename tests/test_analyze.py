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
