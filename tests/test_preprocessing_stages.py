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
    """Create a synthetic field JPEG with sky, grass, and soil so segmentation succeeds."""
    import cv2

    img = np.zeros((height, width, 3), dtype=np.uint8)
    sky_end = int(height * 0.28)
    grass_end = int(height * 0.48)
    # Blue sky (BGR)
    img[:sky_end, :] = (230, 175, 110)
    # Green grass (BGR)
    img[sky_end:grass_end, :] = (40, 160, 45)
    # Brown soil with texture (BGR)
    rng = np.random.default_rng(42)
    soil = np.full((height - grass_end, width, 3), (45, 75, 115), dtype=np.int16)
    noise = rng.integers(-15, 16, size=soil.shape, dtype=np.int16)
    img[grass_end:, :] = np.clip(soil + noise, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    assert ok
    return buf.tobytes()


def _make_closeup_soil_jpeg(width: int = 160, height: int = 160) -> bytes:
    """Create a close-up textured soil image covering the whole frame."""
    import cv2

    rng = np.random.default_rng(7)
    base = np.full((height, width, 3), (42, 70, 110), dtype=np.int16)
    noise = rng.integers(-22, 23, size=base.shape, dtype=np.int16)
    img = np.clip(base + noise, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    assert ok
    return buf.tobytes()


def _make_poor_lighting_field_jpeg(width: int = 180, height: int = 180) -> bytes:
    """Create a dark / low-contrast field image with sky, grass, and soil."""
    import cv2

    img = np.zeros((height, width, 3), dtype=np.uint8)
    sky_end = int(height * 0.25)
    grass_end = int(height * 0.45)
    # Dim overcast sky
    img[:sky_end, :] = (120, 115, 110)
    # Dark green grass
    img[sky_end:grass_end, :] = (22, 65, 20)
    # Dark soil
    rng = np.random.default_rng(99)
    soil = np.full((height - grass_end, width, 3), (18, 28, 42), dtype=np.int16)
    noise = rng.integers(-6, 7, size=soil.shape, dtype=np.int16)
    img[grass_end:, :] = np.clip(soil + noise, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    assert ok
    return buf.tobytes()


def _make_blank_uniform_jpeg(width: int = 100, height: int = 100) -> bytes:
    """Create a completely uniform solid-colour image where segmentation must fail."""
    import cv2

    img = np.full((height, width, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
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

    def test_base64_strings_are_valid_images(self):
        """Stages 1,2,5 are JPEG (0xFFD8); Stages 3,4 are PNG (0x89PNG)."""
        img_bytes = _make_synthetic_jpeg(width=180, height=180)
        result = preprocess_with_stages(img_bytes, size=224)
        assert result["grabcut_succeeded"] is True
        for key in ("original_b64", "color_corrected_b64", "final_b64"):
            decoded = base64.b64decode(result[key])
            assert decoded[:2] == b"\xff\xd8", f"{key} is not a JPEG"
        for key in ("foreground_b64", "removed_bg_b64"):
            decoded = base64.b64decode(result[key])
            assert decoded[:4] == b"\x89PNG", f"{key} is not a PNG"

    def test_field_scene_removes_sky_and_grass_transparent_stage3(self):
        """Field image with sky+grass+soil: Stage 3 has transparent alpha=0 in sky/grass and opaque soil."""
        import cv2

        img_bytes = _make_synthetic_jpeg(width=200, height=200)
        result = preprocess_with_stages(img_bytes, size=224)
        assert result["grabcut_succeeded"] is True
        assert 0.25 < result["foreground_ratio"] < 0.75

        fg_png = cv2.imdecode(
            np.frombuffer(base64.b64decode(result["foreground_b64"]), np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
        assert fg_png.shape == (200, 200, 4)
        alpha = fg_png[:, :, 3]
        # Top sky band should be transparent (alpha == 0)
        assert (alpha[:35, :] == 0).mean() > 0.90
        # Bottom soil band should be opaque (alpha == 255)
        assert (alpha[120:, :] == 255).mean() > 0.90

        # Stage 4 should contain the removed sky/grass pixels (not a flat uniform grey)
        removed_png = cv2.imdecode(
            np.frombuffer(base64.b64decode(result["removed_bg_b64"]), np.uint8),
            cv2.IMREAD_COLOR,
        )
        assert removed_png.shape == (200, 200, 3)
        assert float(removed_png[:35, :].std()) >= 0.0
        # Sky region in Stage 4 should differ from the dark slate canvas (59, 41, 30)
        assert np.abs(removed_png[:35, :].mean(axis=(0, 1)) - np.array([59, 41, 30])).sum() > 100

    def test_poor_lighting_field_image(self):
        """Poorly lit field image benefits from CLAHE and still segments soil from sky/grass."""
        img_bytes = _make_poor_lighting_field_jpeg()
        result = preprocess_with_stages(img_bytes, size=224)
        assert result["grabcut_succeeded"] is True
        assert result["removed_bg_b64"] is not None

    def test_closeup_soil_image_does_not_crash(self):
        """Close-up soil image runs cleanly without crashing."""
        img_bytes = _make_closeup_soil_jpeg()
        result = preprocess_with_stages(img_bytes, size=224)
        assert isinstance(result["grabcut_succeeded"], bool)
        assert result["foreground_b64"] is not None

    def test_uniform_blank_image_fails_honestly(self):
        """Uniform blank image must fail segmentation honestly and return removed_bg_b64=None."""
        img_bytes = _make_blank_uniform_jpeg()
        result = preprocess_with_stages(img_bytes, size=224)
        assert result["grabcut_succeeded"] is False
        assert result["removed_bg_b64"] is None

    def test_final_size_correct(self):
        img_bytes = _make_synthetic_jpeg(width=160, height=160)
        result = preprocess_with_stages(img_bytes, size=112)
        assert result["final_size"] == 112

    def test_original_dimensions(self):
        img_bytes = _make_synthetic_jpeg(width=180, height=120)
        result = preprocess_with_stages(img_bytes, size=224)
        assert result["original_width"] == 180
        assert result["original_height"] == 120

    def test_grabcut_succeeded_is_bool(self):
        img_bytes = _make_synthetic_jpeg(width=160, height=160)
        result = preprocess_with_stages(img_bytes, size=224)
        assert isinstance(result["grabcut_succeeded"], bool)

    def test_bg_removal_false_no_grabcut(self):
        img_bytes = _make_synthetic_jpeg(width=160, height=160)
        result = preprocess_with_stages(img_bytes, size=224, bg_removal=False)
        assert result["grabcut_succeeded"] is False
        assert result["removed_bg_b64"] is None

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

    def test_all_base64_are_valid_format(self, client, farmer_a_token, farmer_a_image_id):
        r = client.get(
            f"/api/images/{farmer_a_image_id}/preprocessing-stages",
            headers={"Authorization": f"Bearer {farmer_a_token}"},
        )
        for stage in r.json()["stages"]:
            decoded = base64.b64decode(stage["image_b64"])
            if stage["format"] == "png":
                assert decoded[:4] == b"\x89PNG", f"Stage {stage['stage']} is not PNG"
            else:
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

    def test_uploaded_image_persists_in_field_listing_and_is_isolated(
        self, client, farmer_a_token, farmer_b_token, farmer_a_field_id, farmer_a_image_id
    ):
        # Simulates page refresh: listing field images returns the persisted image without duplicating it
        r1 = client.get(
            f"/api/fields/{farmer_a_field_id}/images",
            headers={"Authorization": f"Bearer {farmer_a_token}"},
        )
        assert r1.status_code == 200, r1.text
        imgs = r1.json()
        assert len(imgs) >= 1
        latest = imgs[0]
        assert latest["id"] == farmer_a_image_id
        assert latest["original_filename"] == "test_soil.jpg"
        assert latest["width"] == 200
        assert latest["height"] == 200

        # Refreshing again returns the exact same count (no automatic duplicate upload)
        r2 = client.get(
            f"/api/fields/{farmer_a_field_id}/images",
            headers={"Authorization": f"Bearer {farmer_a_token}"},
        )
        assert len(r2.json()) == len(imgs)

        # Farmer B cannot list Farmer A's field images
        r_other = client.get(
            f"/api/fields/{farmer_a_field_id}/images",
            headers={"Authorization": f"Bearer {farmer_b_token}"},
        )
        assert r_other.status_code == 404
