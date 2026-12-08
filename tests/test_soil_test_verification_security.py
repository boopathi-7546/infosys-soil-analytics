"""Security tests preventing ordinary farmers from self-certifying laboratory_verified."""
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def _register_and_create_field(client: TestClient, email: str) -> tuple[dict, int]:
    res = client.post(
        "/api/auth/register",
        json={"full_name": "Security Farmer", "email": email, "password": "password123"},
    )
    if res.status_code == 400:
        res = client.post("/api/auth/login", json={"email": email, "password": "password123"})
    token = res.json()["access_token"]
    hdrs = {"Authorization": f"Bearer {token}"}
    fid = client.post("/api/fields", json={"name": "Security Plot"}, headers=hdrs).json()["id"]
    return hdrs, fid


def _base_payload() -> dict:
    return {
        "nitrogen": 120.0,
        "phosphorus": 25.0,
        "potassium": 180.0,
        "ph": 6.5,
        "organic_matter": 1.8,
        "moisture": 32.0,
    }


def test_soil_test_defaults_to_unverified_and_allows_sensor_estimate(client):
    hdrs, fid = _register_and_create_field(client, "sec.default@example.com")

    res_default = client.post(f"/api/fields/{fid}/soil-tests", json=_base_payload(), headers=hdrs)
    assert res_default.status_code == 201, res_default.text
    assert res_default.json()["verification_status"] == "user_entered_unverified"
    assert res_default.json()["data_provenance"] == "User-Entered Record (Unverified)"

    payload_sensor = {**_base_payload(), "verification_status": "field_sensor_estimate"}
    res_sensor = client.post(f"/api/fields/{fid}/soil-tests", json=payload_sensor, headers=hdrs)
    assert res_sensor.status_code == 201, res_sensor.text
    assert res_sensor.json()["verification_status"] == "field_sensor_estimate"
    assert res_sensor.json()["data_provenance"] == "Field Sensor Estimate (Unverified)"


def test_ordinary_user_cannot_self_certify_laboratory_verified(client):
    hdrs, fid = _register_and_create_field(client, "sec.block@example.com")
    before = client.get(f"/api/fields/{fid}/soil-tests", headers=hdrs).json()

    for attempt in ("laboratory_verified", "Laboratory_Verified", " laboratory_verified "):
        res = client.post(
            f"/api/fields/{fid}/soil-tests",
            json={**_base_payload(), "verification_status": attempt},
            headers=hdrs,
        )
        assert res.status_code == 403, res.text
        assert "laboratory_verified" in res.json()["detail"]

    res_bad = client.post(
        f"/api/fields/{fid}/soil-tests",
        json={**_base_payload(), "verification_status": "verified"},
        headers=hdrs,
    )
    assert res_bad.status_code == 422

    after = client.get(f"/api/fields/{fid}/soil-tests", headers=hdrs).json()
    assert len(after) == len(before)


def test_unauthenticated_soil_test_creation_still_rejected(client):
    res = client.post("/api/fields/1/soil-tests", json=_base_payload())
    assert res.status_code == 401

