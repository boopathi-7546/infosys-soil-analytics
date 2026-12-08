# Phase E7.1 — Laboratory Verification Self-Certification Security Fix Report

**Branch:** `main` (`HEAD b64b2aa`, uncommitted security fix)  
**Date:** 2026-12-05  
**Reference Audit:** [`PHASE_E6_COLLECTION_INFRASTRUCTURE_READINESS_REPORT.md`](PHASE_E6_COLLECTION_INFRASTRUCTURE_READINESS_REPORT.md)

---

## 1. Root Cause

`SoilTestIn` in `app/schemas.py` previously accepted `verification_status: Literal["laboratory_verified", "user_entered_unverified", "field_sensor_estimate"] | None = None`, and `create_soil_test` in `app/routers/soil_tests.py` persisted `body.verification_status` directly to PostgreSQL. Any ordinary authenticated farmer could self-certify unverified measurements as `"laboratory_verified"` without laboratory evidence or reviewer approval.

---

## 2. Files Modified / Added

- **Modified Application Files:**
  - [`app/schemas.py`](app/schemas.py): Replaced `ALLOWED_VERIFICATION_STATUSES` with `CLIENT_CREATABLE_VERIFICATION_STATUSES = ("user_entered_unverified", "field_sensor_estimate")` and typed `SoilTestIn.verification_status` as `str | None = None` for explicit server-side authorization checks.
  - [`app/routers/soil_tests.py`](app/routers/soil_tests.py): Enforced server-side validation in `create_soil_test`:
    - Omitted (`None`) -> defaults to `"user_entered_unverified"`.
    - `"laboratory_verified"` (case/whitespace normalized) -> raises **`HTTP 403 Forbidden`** (`"Only an authorized laboratory verification workflow may assign 'laboratory_verified'."`).
    - Any value outside `CLIENT_CREATABLE_VERIFICATION_STATUSES` -> raises **`HTTP 422 Unprocessable Content`**.
    - `"user_entered_unverified"` and `"field_sensor_estimate"` remain allowed.
- **Modified / Added Tests:**
  - [`tests/test_ml_data_collection.py`](tests/test_ml_data_collection.py): Updated `test_create_soil_test_with_metadata_and_pair_image` to stop submitting `"laboratory_verified"` from a farmer account and verify default `"user_entered_unverified"`.
  - [`tests/test_soil_test_verification_security.py`](tests/test_soil_test_verification_security.py): Added 3 dedicated security tests covering default unverified status, `field_sensor_estimate`, `HTTP 403` rejection of `"laboratory_verified"` (including case/whitespace variants) with zero DB row insertion, `HTTP 422` for invalid statuses, and `HTTP 401` for unauthenticated requests.

---

## 3. Verification & Test Results

- **Targeted Security & Collection Tests (`pytest tests/test_soil_test_verification_security.py tests/test_ml_data_collection.py -v`):**
  - **`6 passed, 4 warnings in 4.68s`**
- **Full Test Suite (`pytest -q`):**
  - **`227 passed, 43 warnings in 128.58s (0:02:08)`**

---

## 4. Backward Compatibility Assessment

- Existing PostgreSQL `soil_tests` rows (including any pre-existing records) were **not** altered or relabeled.
- `_enrich()` in `app/routers/soil_tests.py` still maps `"laboratory_verified"` -> `"Laboratory Verified"`, `"field_sensor_estimate"` -> `"Field Sensor Estimate (Unverified)"`, and `"user_entered_unverified"` -> `"User-Entered Record (Unverified)"` on read endpoints (`GET /api/fields/{id}/soil-tests`, `GET /api/soil-tests/{id}`).
- All existing soil-test fields (units, `testing_method`, `sample_depth_cm`, `bulk_density`, `image_id` pairing) continue to function identically.

---

## 5. Safety & Integrity Confirmation

- **PostgreSQL `soildb`:** Untouched (`analysis_results: 37`, `farmers: 11`, `fields: 19`, `soil_images: 41`, `soil_tests: 31`; `0` migrations run).
- **Datasets & Templates:** Untouched.
- **Model Checkpoints:** Untouched (verified SHA-256 hashes for `soil_classifier`, `soil_texture_classifier`, and `npk_deficiency_xgboost` match pre-E7.1 values).
- **Git:** No commits or pushes performed.

