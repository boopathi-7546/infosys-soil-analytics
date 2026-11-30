"""Tests for the image preprocessing stages API and service.

Tests cover:
- preprocess_with_stages() returns all 5 stage keys as non-empty base64 strings
- preprocess_with_stages() on a minimal synthetic image (no real image file needed)
- GrabCut failure fallback: grabcut_succeeded=False
- remove_background_with_mask() returns mask and bool
- API GET /api/images/{id}/preprocessing-stages requires auth (401 without token)
- API returns 404 for a non-existent image ID
- API farmer isolation: farmer B cannot read farmer A's image stages
- Returned base64 strings are valid JPEG data
- stage count in response equals 5
- final_size in response matches the size query parameter
"""
from __future__ import annotations

import base64
import io
import struct

import numpy as np
import pytest

from app.services.preprocessing import preprocess_with_stages, remove_background_with_mask

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_synthetic_jpeg(width: int = 64, height: int = 64) -> bytes:
    """Create a minimal valid JPEG of a solid-colour image using OpenCV."""
    import cv2

    img = np.zeros((height, width, 3), dtype=np.uint8)
    # Brown/soil-like colour
    img[:] = (60, 100, 140)  # BGR: brownish
    # Add a rough circle in the centre so GrabCut has something to segment
    cv2.circle(img, (width // 2, height // 2), width // 3, (80, 130, 160), -1)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    return buf.tobytes()


# ---------------------------------------------------------------------------
# Service-level tests
# ---------------------------------------------------------------------------


class TestPreprocessWithStages:
    def test_returns_all_keys(self):
        img_bytes = _make_synthetic_jpeg()
        result = preprocess_with_stages(img_bytes, size=224)
        expected_keys = {
            "original_b64",
            "color_corrected_b64",
            "foreground_b64",
            "removed_bg_b64",
            "final_b64",
            "original_width",
            "original_height",
            "final_size",
            "grabcut_succeeded",
        }
        assert expected_keys.issubset(result.keys())

    def test_base64_strings_non_empty(self):
        img_bytes = _make_synthetic_jpeg()
        result = preprocess_with_stages(img_bytes, size=224)
        for key in ("original_b64", "color_corrected_b64", "foreground_b64", "removed_bg_b64", "final_b64"):
            assert isinstance(result[key], str)
            assert len(result[key]) > 100, f"{key} base64 string too short"

    def test_base64_strings_are_valid_jpeg(self):
        """Each base64 string should decode to a JPEG (starts with 0xFFD8)."""
        img_bytes = _make_synthetic_jpeg()
        result = preprocess_with_stages(img_bytes, size=224)
        for key in ("original_b64", "color_corrected_b64", "foreground_b64", "removed_bg_b64", "final_b64"):
            decoded = base64.b64decode(result[key])
            assert decoded[:2] == b"\xff\xd8", f"{key} is not a JPEG"

    def test_final_size_correct(self):
        img_bytes = _make_synthetic_jpeg()
        result = preprocess_with_stages(img_bytes, size=112)
        assert result["final_size"] == 112

    def test_original_dimensions(self):
        img_bytes = _make_synthetic_jpeg(width=80, height=60)
        result = preprocess_with_stages(img_bytes, size=224)
        assert result["original_width"] == 80
        assert result["original_height"] == 60

    def test_grabcut_succeeded_is_bool(self):
        img_bytes = _make_synthetic_jpeg()
        result = preprocess_with_stages(img_bytes, size=224)
        assert isinstance(result["grabcut_succeeded"], bool)

    def test_bg_removal_false_no_grabcut(self):
        img_bytes = _make_synthetic_jpeg()
        result = preprocess_with_stages(img_bytes, size=224, bg_removal=False)
        assert result["grabcut_succeeded"] is False

    def test_invalid_bytes_raises(self):
        with pytest.raises(Exception):
            preprocess_with_stages(b"not an image", size=224)


class TestRemoveBackgroundWithMask:
    def test_returns_tuple_of_three(self):
        import cv2
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        img[:] = (60, 100, 140)
        cv2.circle(img, (32, 32), 20, (80, 130, 160), -1)
        foreground, mask, succeeded = remove_background_with_mask(img)
        assert foreground.shape == img.shape
        assert mask.shape == img.shape[:2]
        assert isinstance(succeeded, bool)

    def test_mask_is_uint8(self):
        import cv2
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        img[:] = (60, 100, 140)
        cv2.circle(img, (32, 32), 20, (80, 130, 160), -1)
        _, mask, _ = remove_background_with_mask(img)
        assert mask.dtype == np.uint8

    def test_tiny_image_fallback(self):
        """Very small images may cause GrabCut to fail; must not raise."""
        img = np.ones((5, 5, 3), dtype=np.uint8) * 128
        foreground, mask, succeeded = remove_background_with_mask(img)
        # Should return without raising; grabcut may or may not succeed
        assert foreground.shape == img.shape


# ---------------------------------------------------------------------------
# API endpoint tests
# ---------------------------------------------------------------------------


from fastapi.testclient import TestClient
from app.main import app


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


@pytest.fixture(scope="module")
def farmer_a_token(client):
    uname = "PrepStages Farmer A"
    pw = "PrepA!99abc"
    email = "prepstages_farmer_a7@example.com"
    client.post("/api/auth/register", json={"full_name": uname, "email": email, "password": pw})
    r = client.post("/api/auth/login", json={"email": email, "password": pw})
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


@pytest.fixture(scope="module")
def farmer_b_token(client):
    uname = "PrepStages Farmer B"
    pw = "PrepB!99abc"
    email = "prepstages_farmer_b7@example.com"
    client.post("/api/auth/register", json={"full_name": uname, "email": email, "password": pw})
    r = client.post("/api/auth/login", json={"email": email, "password": pw})
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


@pytest.fixture(scope="module")
def farmer_a_field_id(client, farmer_a_token):
    r = client.post(
        "/api/fields",
        json={"name": "PrepStages Test Field A", "location": "Test Farm", "area_hectares": 1.0},
        headers={"Authorization": f"Bearer {farmer_a_token}"},
    )
    assert r.status_code == 201, r.text
    return r.json()["id"]


@pytest.fixture(scope="module")
def farmer_a_image_id(client, farmer_a_token, farmer_a_field_id):
    """Upload a synthetic JPEG and return the image ID."""
    img_bytes = _make_synthetic_jpeg(width=200, height=200)
    r = client.post(
        f"/api/fields/{farmer_a_field_id}/images",
        files={"file": ("test_soil.jpg", img_bytes, "image/jpeg")},
        headers={"Authorization": f"Bearer {farmer_a_token}"},
    )
    assert r.status_code in (200, 201), r.text
    return r.json()["image"]["id"]


class TestPreprocessingStagesEndpoint:
    def test_success_returns_5_stages(self, client, farmer_a_token, farmer_a_image_id):
        r = client.get(
            f"/api/images/{farmer_a_image_id}/preprocessing-stages",
            headers={"Authorization": f"Bearer {farmer_a_token}"},
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert "stages" in body
        assert len(body["stages"]) == 5

    def test_stage_numbers_1_to_5(self, client, farmer_a_token, farmer_a_image_id):
        r = client.get(
            f"/api/images/{farmer_a_image_id}/preprocessing-stages",
            headers={"Authorization": f"Bearer {farmer_a_token}"},
        )
        body = r.json()
        stage_numbers = [s["stage"] for s in body["stages"]]
        assert stage_numbers == [1, 2, 3, 4, 5]

    def test_all_stages_have_image_b64(self, client, farmer_a_token, farmer_a_image_id):
        r = client.get(
            f"/api/images/{farmer_a_image_id}/preprocessing-stages",
            headers={"Authorization": f"Bearer {farmer_a_token}"},
        )
        for stage in r.json()["stages"]:
            assert "image_b64" in stage
            assert len(stage["image_b64"]) > 100

    def test_all_base64_are_jpeg(self, client, farmer_a_token, farmer_a_image_id):
        r = client.get(
            f"/api/images/{farmer_a_image_id}/preprocessing-stages",
            headers={"Authorization": f"Bearer {farmer_a_token}"},
        )
        for stage in r.json()["stages"]:
            decoded = base64.b64decode(stage["image_b64"])
            assert decoded[:2] == b"\xff\xd8", f"Stage {stage['stage']} is not JPEG"

    def test_final_stage_uses_requested_size(self, client, farmer_a_token, farmer_a_image_id):
        r = client.get(
            f"/api/images/{farmer_a_image_id}/preprocessing-stages?size=112",
            headers={"Authorization": f"Bearer {farmer_a_token}"},
        )
        body = r.json()
        assert body["final_size"] == 112
        final_stage = body["stages"][-1]
        assert final_stage["width"] == 112
        assert final_stage["height"] == 112

    def test_requires_auth(self, client, farmer_a_image_id):
        r = client.get(f"/api/images/{farmer_a_image_id}/preprocessing-stages")
        assert r.status_code == 401

    def test_nonexistent_image_404(self, client, farmer_a_token):
        r = client.get(
            "/api/images/999999/preprocessing-stages",
            headers={"Authorization": f"Bearer {farmer_a_token}"},
        )
        assert r.status_code == 404

    def test_farmer_isolation_404(self, client, farmer_b_token, farmer_a_image_id):
        """Farmer B should not be able to see Farmer A's image stages."""
        r = client.get(
            f"/api/images/{farmer_a_image_id}/preprocessing-stages",
            headers={"Authorization": f"Bearer {farmer_b_token}"},
        )
        assert r.status_code == 404

    def test_response_contains_grabcut_bool(self, client, farmer_a_token, farmer_a_image_id):
        r = client.get(
            f"/api/images/{farmer_a_image_id}/preprocessing-stages",
            headers={"Authorization": f"Bearer {farmer_a_token}"},
        )
        body = r.json()
        assert "grabcut_succeeded" in body
        assert isinstance(body["grabcut_succeeded"], bool)

    def test_stage_labels_present(self, client, farmer_a_token, farmer_a_image_id):
        r = client.get(
            f"/api/images/{farmer_a_image_id}/preprocessing-stages",
            headers={"Authorization": f"Bearer {farmer_a_token}"},
        )
        labels = [s["label"] for s in r.json()["stages"]]
        assert "Original Image" in labels
        assert "Colour-Corrected" in labels
        assert any("Final" in lbl for lbl in labels)
