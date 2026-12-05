"""Unit and integration tests for the CNN Model Analytics API endpoints."""
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def test_cnn_metrics_endpoint(client):
    res = client.get("/api/cnn/metrics")
    assert res.status_code == 200
    data = res.json()
    assert "accuracy" in data
    assert "macro_avg" in data
    assert "classification_report" in data
    assert "confusion_matrix" in data
    assert data["total_test_samples"] == 181
    assert data["best_epoch"] == 6
    assert data["seed"] == 42
    assert "balanced_accuracy" in data

    # Verify all 6 soil classes are present
    expected_classes = [
        "alluvial_soil",
        "black_soil",
        "clay_soil",
        "laterite_soil",
        "red_soil",
        "sandy_soil",
    ]
    report = data["classification_report"]
    for cls_name in expected_classes:
        assert cls_name in report
        assert "precision" in report[cls_name]
        assert "recall" in report[cls_name]
        assert "f1-score" in report[cls_name]
        assert "support" in report[cls_name]


def test_cnn_training_curves_endpoint(client):
    res = client.get("/api/cnn/training-curves")
    assert res.status_code == 200
    assert "image/png" in res.headers.get("content-type", "")
    assert len(res.content) > 1000


def test_cnn_confusion_matrix_endpoint(client):
    res = client.get("/api/cnn/confusion-matrix")
    assert res.status_code == 200
    assert "image/png" in res.headers.get("content-type", "")
    assert len(res.content) > 1000


def test_ml_capabilities_endpoint(client):
    res = client.get("/api/cnn/capabilities")
    assert res.status_code == 200
    data = res.json()
    assert "active_features" in data
    assert "blocked_features" in data
    assert data["active_features"]["soil_type_classification"]["model"] == "EfficientNet-B0"
    assert data["active_features"]["historical_soil_trends"]["is_ml_forecast"] is False
    for key in (
        "soil_texture_classification",
        "visible_deficiency_classification",
        "gradient_boosted_nutrient_ml",
        "shap_explainability",
        "ml_degradation_forecast",
    ):
        assert key in data["active_features"]
    assert "hybrid_fusion_model" in data["blocked_features"]


def test_single_cnn_capabilities_route_and_dynamic_metrics(client):
    import json
    from pathlib import Path
    from app.routers.cnn import router as cnn_router

    cap_routes = [r for r in cnn_router.routes if getattr(r, "path", None) == "/cnn/capabilities"]
    assert len(cap_routes) == 1
    openapi_paths = client.get("/openapi.json").json()["paths"]
    assert "/api/cnn/capabilities" in openapi_paths

    metrics_path = Path("models/soil_classifier/metrics.json")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    res = client.get("/api/cnn/capabilities")
    assert res.status_code == 200
    soil_cap = res.json()["active_features"]["soil_type_classification"]
    expected_acc = metrics.get("accuracy") if metrics.get("accuracy") is not None else metrics.get("test_accuracy")
    expected_f1 = metrics.get("macro_avg", {}).get("f1_score") or metrics.get("macro_avg", {}).get("f1")
    assert soil_cap["test_accuracy"] == expected_acc
    assert soil_cap["macro_f1"] == expected_f1
