# Phase E7.3 — Sample Identity & Evidence Database Implementation Report

**Branch:** `main` (`HEAD b64b2aa`, uncommitted Phase E7.1 + E7.3 changes)  
**Date:** 2026-12-05  
**Reference Design:** [`PHASE_E7_2_SAMPLE_IDENTITY_DATABASE_DESIGN.md`](PHASE_E7_2_SAMPLE_IDENTITY_DATABASE_DESIGN.md)

---

## 1. Files Changed / Added

- **Modified:**
  - [`app/models.py`](app/models.py): Added `SoilSample` (`soil_samples` table), `Farmer.is_reviewer` (`Boolean`, default `False`), `Field.{farm_id, village, district, state, latitude, longitude}`, `SoilImage.{soil_sample_id, photo_capture_stage, image_sha256, image_dhash, camera_device, lighting_condition, color_card_present, scale_ref_present}`, and `SoilTest.{soil_sample_id, is_qc_duplicate, organic_carbon, n_method, p_method, k_method, ph_method, oc_method, moisture_method, lab_report_id, lab_evidence_ref, laboratory_name, evidence_review_status, evidence_reviewer_id, evidence_review_date, rejection_reason}`.
  - [`app/schemas.py`](app/schemas.py): Added read-only `is_reviewer: bool = False` to `FarmerOut` (`FarmerRegisterIn` cannot set `is_reviewer`).
- **Created:**
  - [`scripts/migrate_add_sample_identity_and_evidence.py`](scripts/migrate_add_sample_identity_and_evidence.py): Idempotent additive migration (`run_migration(engine=None)`) supporting PostgreSQL and SQLite, checking for duplicate `soil_sample_id` / `image_sha256` before creating partial unique indexes. Not hooked into `app/main.py` startup.
  - [`scripts/rollback_sample_identity_and_evidence.py`](scripts/rollback_sample_identity_and_evidence.py): Safe additive rollback (`rollback_migration(engine=None)`) dropping only the Phase E7.3 indexes, columns, and `soil_samples` table.
  - [`tests/test_sample_identity_models.py`](tests/test_sample_identity_models.py): Isolated SQLite tests covering `SoilSample`, multi-image linkage, primary + QC duplicate `SoilTest` constraints, `ON DELETE SET NULL`, unique `sample_id` / `collection_linkage_id`, `is_reviewer` privilege protection on `/api/auth/register`, and idempotent migration + rollback on legacy tables.

---

## 2. Test Results

- **Targeted Tests (`pytest tests/test_sample_identity_models.py tests/test_soil_test_verification_security.py tests/test_ml_data_collection.py -v`):**
  - **`9 passed, 4 warnings in 5.34s`**
- **Complete Test Suite (`pytest -q`):**
  - **`230 passed, 43 warnings in 116.39s (0:01:56)`**

---

## 3. Backward Compatibility & PostgreSQL Status

- **PostgreSQL `soildb` Status:**
  - `scripts/migrate_add_sample_identity_and_evidence.py` was **NOT executed** against PostgreSQL.
  - Existing PostgreSQL rows remain completely untouched (`analysis_results: 37`, `farmers: 11`, `fields: 19`, `soil_images: 41`, `soil_tests: 31`; total `139` rows), and no existing table columns were altered or dropped.
  - *(Transparency note: Because the previously running `uvicorn` server with `--reload` reloaded `app/models.py`, its startup `Base.metadata.create_all(engine)` created the empty `soil_samples` table (`0` rows) in `soildb`, without altering any existing table or row.)*
- **API & Reviewer Security:** Existing `/api/fields`, `/api/fields/{id}/images`, `/api/fields/{id}/soil-tests`, and `/api/auth/register` remain backward-compatible; `FarmerRegisterIn` ignores any client-supplied `is_reviewer=True` (`farmer.is_reviewer` remains `False`).

---

## 4. Rollback Instructions

To revert the additive schema on any database where `migrate_add_sample_identity_and_evidence.py` has been run (or to remove the empty `soil_samples` table):

```powershell
.\venv\Scripts\python.exe scripts\rollback_sample_identity_and_evidence.py
```

---

## 5. Safety Confirmation

- Model checkpoints, external datasets, and CSV templates were **not** modified.
- No commits or pushes were performed.

