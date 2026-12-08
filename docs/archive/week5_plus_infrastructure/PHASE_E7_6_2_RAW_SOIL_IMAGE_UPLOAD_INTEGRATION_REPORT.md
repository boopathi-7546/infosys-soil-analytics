# Phase E7.6.2 – Raw Soil Image Upload Integration Report

**Status:** COMPLETE — Verified & Ready for Phase E7.6.3 Approval  
**Scope:** Raw-soil image upload integration with `SoilSample` (`soil_sample_id`, `photo_capture_stage`, `image_sha256`, capture metadata). Zero schema migrations required.

---

## 1. Files Changed

| File | Change Type | Summary |
| :--- | :--- | :--- |
| `app/models.py` | Modified | Added `uq_soil_images_sha256` (`Index(..., unique=True, sqlite_where=text("image_sha256 IS NOT NULL"), postgresql_where=text("image_sha256 IS NOT NULL"))`) to `SoilImage.__table_args__`, matching PostgreSQL `soildb` for SQLite test parity. |
| `app/schemas.py` | Modified | Added `ALLOWED_RAW_PHOTO_CAPTURE_STAGES`; extended `ImageOut` and `Base64UploadIn` with optional `soil_sample_id`, `photo_capture_stage`, `camera_device`, `lighting_condition`, `color_card_present`, `scale_ref_present`, and `image_sha256` (output). |
| `app/routers/images.py` | Modified | Added `_validate_sample_and_stage()` and `_persist_validated_soil_image()` shared across `POST /fields/{field_id}/images`, `POST /images/upload`, and `POST /images/upload-base64`. |
| `tests/test_raw_soil_image_upload_integration.py` | Created | Added 3 tests covering sample linkage, stage validation, `liquid_extract` rejection, SHA-256 persistence & duplicate rejection, invalid/oversized/DB-rollback cleanup, and real PostgreSQL concurrent duplicate upload. |
| `tests/test_verified_paired_dataset_exporter.py` | Modified | Updated `_seed_pair` colors and `DUPIMG_B` (`omit_image_sha256=True`) so distinct seeded pairs produce distinct JPEG DCT hashes under `uq_soil_images_sha256` while preserving duplicate-SHA exporter testing. |

---

## 2. API Request Examples

### Multipart Sample-Linked Raw-Soil Image Upload
`POST /api/fields/{field_id}/images` (or `POST /api/images/upload`)
- Form fields:
  - `file`: JPEG/PNG raw-soil photograph
  - `soil_sample_id`: `1`
  - `photo_capture_stage`: `pre_bagging_in_situ` (`composite_tray_pre_quartering` | `core_exposed_face`)
  - Optional metadata: `camera_device`, `lighting_condition`, `color_card_present`, `scale_ref_present`, `captured_at`
- Response: `201 Created` (`ImageUploadOut`) with `soil_sample_id`, `photo_capture_stage`, and `image_sha256`.

### Base64 Camera Capture Upload
`POST /api/images/upload-base64`
```json
{
  "field_id": 1,
  "image_data": "data:image/jpeg;base64,...",
  "soil_sample_id": 1,
  "photo_capture_stage": "composite_tray_pre_quartering",
  "camera_device": "Pixel 8"
}
```

---

## 3. Sample Linkage, Capture-Stage & SHA-256 Behavior

- **Sample Linkage:** When `soil_sample_id` is supplied, `_validate_sample_and_stage()` verifies the `SoilSample` exists and belongs to `current_farmer.id` (`404` otherwise), verifies `sample.field_id == field.id` (`422` on mismatch), and requires a valid `photo_capture_stage` (`422` if omitted). Legacy uploads without `soil_sample_id` remain backward-compatible.
- **Capture-Stage Validation:** Only `pre_bagging_in_situ`, `composite_tray_pre_quartering`, and `core_exposed_face` are accepted; `liquid_extract` and any other value return `422 Unprocessable Content`.
- **SHA-256 & Concurrent Deduplication:** For sample-linked uploads, `image_sha256` is computed server-side from the normalized stored bytes (`result.data`), persisted in `SoilImage.image_sha256`, and protected by `uq_soil_images_sha256` (`IntegrityError` → `db.rollback()`, `storage.delete_image(rel_path)`, `409 Conflict`).

---

## 4. Test Results

- **Targeted Suite (`tests/test_raw_soil_image_upload_integration.py`, `tests/test_soil_samples_api.py`, `tests/test_ml_data_collection.py`):**
  - Result: **`8 passed, 4 warnings in 8.96s`**
  - Real PostgreSQL concurrency test (`test_postgresql_concurrent_duplicate_image_upload`) verified two simultaneous identical sample-linked uploads return `[201, 409]` with only 1 `.jpg` retained on disk.
- **Full Test Suite (`.\venv\Scripts\python.exe -m pytest -q`):**
  - Result: **`255 passed, 43 warnings in 180.18s (0:03:00)`**

---

## 5. Database & Checkpoint Integrity

- **PostgreSQL `soildb` Schema Parity:** `missing_tables = set()`, `extra_tables = set()`, `col_diffs = {}` across all 7 tables.
- **Row Counts (Unchanged):** `analysis_results: 37`, `evidence_review_events: 0`, `farmers: 11`, `fields: 19`, `soil_images: 41`, `soil_samples: 0`, `soil_tests: 31`.
- **`verification_status` Distribution (Unchanged):** `('user_entered_unverified', 20)`, `(None, 11)`.
- **Model Checkpoint SHA-256 Hashes (Unchanged):**
  - `models\soil_classifier\best_model.pth`: `9B6B71A141B98E2EC2E7237BBF02A5AD965037B95AD74D77C572887AE1FE7B47`
  - `models\soil_texture_classifier\best_model.pth`: `75F070861CA5175CFC305ED43B9E1C9D9F7165010EA2B508722AC8423C7BD21`
  - `models\npk_deficiency_xgboost\n_model.joblib`: `BBDFFFC28A8A8A0BD7D903020CD1BB8EBA4EAFD840C7B0B55715F227CBE2D991`

---

## 6. Known Limitations

- Legacy unlinked image uploads (`soil_sample_id=None`) leave `image_sha256=None` to preserve backward compatibility with existing non-sample image workflows; sample-linked raw-soil uploads strictly compute and enforce `uq_soil_images_sha256`.
- `SoilImage` stores `uploaded_at` (no separate `captured_at` column exists on `soil_images`).
- Full end-to-end API-to-exporter integration testing (Phase E7.6.3) is ready to run upon approval.

