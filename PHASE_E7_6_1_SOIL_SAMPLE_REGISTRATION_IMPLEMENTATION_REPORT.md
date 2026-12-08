# Phase E7.6.1 – Soil Sample Registration API Implementation Report

**Status:** COMPLETE — Verified & Ready for Stage B Approval  
**Scope:** SoilSample registration and retrieval API only (zero schema changes; image upload untouched).

---

## 1. Implementation Details

| File | Change Type | Summary |
| :--- | :--- | :--- |
| `app/schemas.py` | Modified | Added `SoilSampleIn` (`ConfigDict(extra="forbid")`, `field_id`, `sample_id`, `collection_linkage_id`, `sample_collected_at`, `sample_depth_cm`, `crop_type`, `crop_stage`, `consent_id`) and `SoilSampleOut`. |
| `app/routers/soil_samples.py` | Created | Implemented `POST /api/soil-samples`, `GET /api/soil-samples`, `GET /api/soil-samples/{sample_ref}` (supporting integer PK or canonical `sample_id` string), field-ownership checks (`get_farmer_field_or_404`), and duplicate `sample_id` / `collection_linkage_id` handling (`409 Conflict` including `IntegrityError` rollback). |
| `app/main.py` | Modified | Registered `soil_samples.router` both without prefix and with `/api` prefix. |
| `tests/test_soil_samples_api.py` | Created | Added isolated API ownership/validation/duplicate tests and real PostgreSQL concurrent duplicate registration test. |

---

## 2. API Examples

### Register a Physical Soil Sample
`POST /api/soil-samples`
```json
{
  "field_id": 1,
  "sample_id": "SAMPLE_E761_001",
  "collection_linkage_id": "BAG_TN_CBE_001",
  "sample_depth_cm": 15.0,
  "crop_type": "Paddy",
  "crop_stage": "Vegetative",
  "consent_id": "CONSENT_001"
}
```
Response: `201 Created` (`SoilSampleOut`), or `409 Conflict` on duplicate `sample_id` / `collection_linkage_id`, `404 Not Found` if `field_id` does not belong to the authenticated farmer, `422 Unprocessable Content` on missing/blank/extra fields (`farmer_id`, etc.), `401 Unauthorized` if unauthenticated.

### List Farmer's Own Samples
`GET /api/soil-samples` (optional `?field_id=1`) → `200 OK` (`list[SoilSampleOut]`).

### Retrieve Single Sample
`GET /api/soil-samples/1` or `GET /api/soil-samples/SAMPLE_E761_001` → `200 OK` (owner) / `404 Not Found` (non-owner or missing).

---

## 3. Test Results

- **Targeted Suite:**
  `.\venv\Scripts\python.exe -m pytest tests/test_soil_samples_api.py tests/test_lab_evidence_review.py tests/test_lab_evidence_upload.py tests/test_soil_test_verification_security.py -v`
  - Result: **`23 passed, 4 warnings in 11.26s`**
  - `test_postgresql_concurrent_duplicate_soil_sample_registration` verified two concurrent `POST /api/soil-samples` requests with identical `sample_id` against real PostgreSQL `soildb` return `[201, 409]`.
- **Full Test Suite (`.\venv\Scripts\python.exe -m pytest -q`):**
  - Result: **`252 passed, 43 warnings in 122.25s (0:02:02)`**

---

## 4. Database & Checkpoint Integrity

- **PostgreSQL `soildb` Schema Parity:** `missing_tables = set()`, `extra_tables = set()`, `col_diffs = {}` across all 7 tables (zero migrations needed).
- **Row Counts (Unchanged):** `analysis_results: 37`, `evidence_review_events: 0`, `farmers: 11`, `fields: 19`, `soil_images: 41`, `soil_samples: 0`, `soil_tests: 31`.
- **`verification_status` Distribution (Unchanged):** `('user_entered_unverified', 20)`, `(None, 11)`.
- **Model Checkpoint SHA-256 Hashes (Unchanged):**
  - `models\soil_classifier\best_model.pth`: `9B6B71A141B98E2EC2E7237BBF02A5AD965037B95AD74D77C572887AE1FE7B47`
  - `models\soil_texture_classifier\best_model.pth`: `75F070861CA5175CFC305ED43B9E1C9D9F7165010EA2B508722AC8423C7BD21`
  - `models\npk_deficiency_xgboost\n_model.joblib`: `BBDFFFC28A8A8A0BD7D903020CD1BB8EBA4EAFD840C7B0B55715F227CBE2D991`

---

## 5. Limitations

- Stage B (linking `SoilImage` to `soil_sample_id`, validating `photo_capture_stage`, and computing `image_sha256` on image upload) is intentionally deferred to the next approved phase.

