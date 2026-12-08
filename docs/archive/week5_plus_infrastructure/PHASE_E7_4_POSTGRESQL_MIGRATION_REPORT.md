# Phase E7.4 — PostgreSQL Migration Execution & Verification Report

**Branch:** `main` (`HEAD b64b2aa`, uncommitted Phase E7.1 + E7.3 changes)  
**Date:** 2026-12-05  
**Target Database:** `soildb` (`PostgreSQL 16.16`, container `soil-analytics-db-1`)

---

## 1. Pre-Migration Backup & Safety Checks

- **Uvicorn Shutdown:** Stopped 3 running `uvicorn` processes (`PID 30860, 13232, 3808`) prior to migration.
- **PostgreSQL Health:** `soil-analytics-db-1` (`postgres:16`) confirmed `Up About an hour (healthy)` on port `5432`.
- **Pre-Migration Backup (`pg_dump -Fc`):**
  - **Filename:** `soildb_pre_e74_20261205.dump` (stored in conversation `scratch/` directory)
  - **Size:** `28,610` bytes
  - **Integrity Verification:** `pg_restore --list` **PASSED** (`77` TOC entries).

---

## 2. Migration Execution

- **Command Executed:**
  ```powershell
  .\venv\Scripts\python.exe scripts\migrate_add_sample_identity_and_evidence.py
  ```
- **Exit Code:** `0` (`0` errors; rollback script was **not** executed).

---

## 3. Before / After Row Counts & Data Integrity

| Table | Before Migration | After Migration & Smoke Tests | Delta |
|---|---:|---:|---:|
| `analysis_results` | `37` | `37` | `0` |
| `farmers` | `11` | `11` | `0` |
| `fields` | `19` | `19` | `0` |
| `soil_images` | `41` | `41` | `0` |
| `soil_samples` | `0` | `0` | `0` |
| `soil_tests` | `31` | `31` | `0` |

- **`soil_tests.verification_status` Distribution (Before -> After):** `[('user_entered_unverified', 20), (None, 11)]` -> `[('user_entered_unverified', 20), (None, 11)]` (**0 existing values modified**).

---

## 4. Schema, Foreign Keys, Indexes & ORM Compatibility

- **ORM-to-PostgreSQL Parity (`inspect(engine)` vs `Base.metadata.tables`):**
  - All 6 tables (`analysis_results`, `farmers`, `fields`, `soil_images`, `soil_samples`, `soil_tests`) have **`missing = []`** and **`extra = []`** columns.
- **Verified Foreign Keys (`ON DELETE`):**
  - `fields.farmer_id -> farmers.id` (`SET NULL`)
  - `soil_samples.field_id -> fields.id` (`CASCADE`)
  - `soil_images.field_id -> fields.id` (`CASCADE`), `soil_sample_id -> soil_samples.id` (`SET NULL`), `soil_test_id -> soil_tests.id` (`SET NULL`)
  - `soil_tests.field_id -> fields.id` (`CASCADE`), `soil_sample_id -> soil_samples.id` (`SET NULL`), `evidence_reviewer_id -> farmers.id` (`SET NULL`)
- **Verified Partial Unique & Query Indexes:**
  - `uq_soil_images_sha256` (`UNIQUE` on `soil_images(image_sha256) WHERE image_sha256 IS NOT NULL`)
  - `uq_soil_tests_primary_sample` (`UNIQUE` on `soil_tests(soil_sample_id) WHERE soil_sample_id IS NOT NULL AND is_qc_duplicate = false`)
  - `ix_fields_farm_id`, `ix_soil_images_soil_sample_id`, `ix_soil_images_image_sha256`, `ix_soil_images_image_dhash`, `ix_soil_tests_soil_sample_id`, `ix_soil_tests_evidence_review_status`.

---

## 5. Live FastAPI + PostgreSQL Smoke Tests (`127.0.0.1:8000`)

- `GET /health` -> `HTTP 200`: `{"status":"ok","db":"connected"}`
- `GET /docs` -> `HTTP 200`
- `POST /api/auth/login` (`pred1@example.com`) -> `HTTP 200` (`farmer_id=3`, `is_reviewer=False`)
- `GET /api/fields` -> `HTTP 200` (`2` fields)
- `GET /api/ml/hybrid-fusion/status` -> `HTTP 200` (`status="architecture_ready_untrained"`, `paired_records_in_db=11`)
- `POST /api/analyze` (`image_id=10` + inline metrics, `0` DB writes) -> `HTTP 200` (`fusion_mode="late_fusion_rule_based"`, `hybrid_neural_fusion_status="architecture_ready_untrained"`, `health_score=52.58`)
- **E7.1 Self-Certification Check:** `POST /api/fields/4/soil-tests` with `verification_status="laboratory_verified"` -> **`HTTP 403 Forbidden`** (`0` rows created).

---

## 6. Full Automated Test Suite (`pytest -q`)

- **Result:** **`230 passed, 43 warnings in 118.07s (0:01:58)`** (`0` failures, `0` skipped).

---

## 7. Remaining Gaps & Safety Confirmation

- **Remaining Gaps (Next Implementation Phases):**
  1. Upload-time `image_sha256` / `image_dhash` computation and duplicate check in `app/routers/images.py`.
  2. `SoilSample` API CRUD, `lab_evidence_ref` upload, and `is_reviewer`-gated approval endpoint.
- **Safety Confirmation:**
  - Zero existing PostgreSQL records were modified (`139` original rows preserved).
  - Model checkpoints, external datasets, and CSV templates remain untouched; no commits or pushes were performed.

