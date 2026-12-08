# Phase E7.2 — Sample Identity & Evidence Database Design

**Branch:** `main` (`HEAD b64b2aa` + uncommitted Phase E7.1 security fix)  
**Date:** 2026-12-05  
**Mode:** Strictly read-only design (no migrations created/executed, no ORM/app/DB/checkpoint changes).

---

## 1. Design Goals & Existing Schema Summary

Currently (`soildb`, `139` total rows: `farmers=11`, `fields=19`, `soil_images=41`, `soil_tests=31`, `analysis_results=37`):
- `SoilImage.soil_test_id` links an image directly to a `SoilTest`, which creates ambiguity when:
  1. Multiple photographs (e.g., `pre_bagging_in_situ` + `composite_tray_pre_quartering`) belong to one physical soil sample, or
  2. Photos are uploaded in the field **before** laboratory results arrive.
- `Field` lacks `farm_id` and structured geographic columns (`village`, `district`, `state`).
- `SoilTest` lacks lab-evidence provenance (`lab_report_id`, `lab_evidence_ref`, `evidence_review_status`), per-assay methods, and `organic_carbon`.
- `SoilImage` lacks `image_sha256` and `image_dhash` for upload-time duplicate detection.

**Core Architectural Choice:** Introduce a **`soil_samples`** anchor table representing one physical soil sample (`sample_id`, `collection_linkage_id`), linked via nullable foreign keys (`soil_sample_id`) from both `soil_images` (`N:1`) and `soil_tests` (`1:1` or `N:1` with `is_primary_lab_record`), while keeping all new columns nullable for **100% backward compatibility** with existing rows.

---

## 2. Proposed Entity-Relationship Diagram

```mermaid
erDiagram
    FARMERS ||--o{ FIELDS : owns
    FARMERS ||--o{ SOIL_TESTS : reviews
    FIELDS ||--o{ SOIL_SAMPLES : contains
    FIELDS ||--o{ SOIL_IMAGES : contains
    FIELDS ||--o{ SOIL_TESTS : contains
    FIELDS ||--o{ ANALYSIS_RESULTS : contains
    SOIL_SAMPLES ||--o{ SOIL_IMAGES : "has photos (1..N)"
    SOIL_SAMPLES ||--o{ SOIL_TESTS : "has lab assay (0..1 / QC)"
    SOIL_IMAGES ||--o{ ANALYSIS_RESULTS : analyzed_in
    SOIL_TESTS ||--o{ ANALYSIS_RESULTS : referenced_in
```

---

## 3. Proposed Tables, Columns, Data Types & Keys

### 3.1 New Table: `soil_samples`
| Column | PostgreSQL Type | Nullable | Key / Constraint / Default | Purpose |
|---|---|---|---|---|
| `id` | `INTEGER` (PK) | `NO` | `PRIMARY KEY` | Surrogate PK |
| `field_id` | `INTEGER` | `NO` | `FK -> fields.id ON DELETE CASCADE` | Parent field |
| `sample_id` | `VARCHAR(64)` | `NO` | `UNIQUE` (e.g. `SAMPLE_0001`) | Canonical physical sample ID |
| `collection_linkage_id` | `VARCHAR(80)` | `NO` | `UNIQUE` (e.g. `BAG_TN_CBE_0001`) | Physical bag tag linking field photo to lab |
| `sample_collected_at` | `TIMESTAMPTZ` | `NO` | `server_default=now()` | Field collection timestamp |
| `sample_depth_cm` | `DOUBLE PRECISION` | `NO` | `DEFAULT 15.0` | Sampling depth (cm) |
| `crop_type` | `VARCHAR(80)` | `YES` | — | Crop at/before sampling |
| `crop_stage` | `VARCHAR(80)` | `YES` | — | Growth/fallow stage |
| `consent_id` | `VARCHAR(80)` | `YES` | — | Anonymized farmer consent reference |
| `created_at` | `TIMESTAMPTZ` | `NO` | `server_default=now()` | Record creation time |

### 3.2 Additive Columns on Existing Tables (All Nullable for Backward Compatibility)

- **`farmers`:**
  - `is_reviewer`: `BOOLEAN NOT NULL DEFAULT FALSE` (RBAC flag authorizing lab-evidence approval).
- **`fields`:**
  - `farm_id`: `VARCHAR(64) NULL` (anonymized farm identifier for `StratifiedGroupKFold` grouping across multi-field farms).
  - `village`: `VARCHAR(120) NULL`, `district`: `VARCHAR(120) NULL`, `state`: `VARCHAR(120) NULL`.
  - `latitude`: `DOUBLE PRECISION NULL`, `longitude`: `DOUBLE PRECISION NULL` (consent-gated WGS84).
- **`soil_images`:**
  - `soil_sample_id`: `INTEGER NULL FK -> soil_samples.id ON DELETE SET NULL`.
  - `photo_capture_stage`: `VARCHAR(40) NULL` (`pre_bagging_in_situ` | `composite_tray_pre_quartering` | `core_exposed_face`).
  - `image_sha256`: `VARCHAR(64) NULL` (hex SHA-256 of uploaded bytes).
  - `image_dhash`: `VARCHAR(16) NULL` (64-bit hex perceptual dHash).
  - `camera_device`: `VARCHAR(120) NULL`, `lighting_condition`: `VARCHAR(40) NULL`.
  - `color_card_present`: `BOOLEAN NULL`, `scale_ref_present`: `BOOLEAN NULL`.
- **`soil_tests`:**
  - `soil_sample_id`: `INTEGER NULL FK -> soil_samples.id ON DELETE SET NULL`.
  - `is_qc_duplicate`: `BOOLEAN NOT NULL DEFAULT FALSE` (distinguishes `5–10%` blind lab QC splits from primary sample records).
  - `organic_carbon`: `DOUBLE PRECISION NULL` (direct Walkley-Black `% OC`, resolving the missing ORM attribute referenced in `soil_tests.py#L120`).
  - `n_method`, `p_method`, `k_method`, `ph_method`, `oc_method`, `moisture_method`: `VARCHAR(80) NULL`.
  - `lab_report_id`: `VARCHAR(120) NULL`, `lab_evidence_ref`: `VARCHAR(500) NULL`, `laboratory_name`: `VARCHAR(160) NULL`.
  - `evidence_review_status`: `VARCHAR(40) NULL` (`PENDING_EVIDENCE_REVIEW` | `EVIDENCE_APPROVED` | `EVIDENCE_REJECTED`).
  - `evidence_reviewer_id`: `INTEGER NULL FK -> farmers.id ON DELETE SET NULL`, `evidence_review_date`: `TIMESTAMPTZ NULL`, `rejection_reason`: `VARCHAR(500) NULL`.

---

## 4. Uniqueness Constraints & Index Recommendations

- **Uniqueness:**
  - `soil_samples.sample_id` (`UNIQUE`) and `soil_samples.collection_linkage_id` (`UNIQUE`).
  - Partial unique index on PostgreSQL for primary lab test per physical sample:
    `CREATE UNIQUE INDEX uq_soil_tests_primary_sample ON soil_tests (soil_sample_id) WHERE soil_sample_id IS NOT NULL AND is_qc_duplicate = FALSE;`
  - Partial unique index on `soil_images.image_sha256` (or per-field/global duplicate warning/block):
    `CREATE UNIQUE INDEX uq_soil_images_sha256 ON soil_images (image_sha256) WHERE image_sha256 IS NOT NULL;`
- **Query & Join Indexes:**
  - `ix_soil_samples_field_id` (`fields` join)
  - `ix_fields_farm_id` (`StratifiedGroupKFold` grouping)
  - `ix_soil_images_soil_sample_id`, `ix_soil_images_dhash`
  - `ix_soil_tests_soil_sample_id`, `ix_soil_tests_evidence_review_status`
  - Existing E0/audit cleanup: `CREATE INDEX IF NOT EXISTS ix_analysis_results_image_id ON analysis_results (image_id);` and `ix_analysis_results_soil_test_id`.

---

## 5. Existing-Record Compatibility, Migration Sequence & Rollback

- **Legacy Compatibility (`139` existing PostgreSQL rows):**
  - All existing `soil_images` (`41`), `soil_tests` (`31`), `fields` (`19`), `farmers` (`11`), and `analysis_results` (`37`) remain valid with `soil_sample_id = NULL` and `is_reviewer = FALSE`. No existing rows are relabeled or deleted.
- **Migration Sequence (Idempotent Additive Script `scripts/migrate_add_sample_identity_and_evidence.py`):**
  1. Create `soil_samples` via `Base.metadata.create_all(engine, tables=[SoilSample.__table__])`.
  2. Add `farmers.is_reviewer` and `fields.*` columns via `ALTER TABLE ... ADD COLUMN`.
  3. Add `soil_images.*` and `soil_tests.*` columns + partial unique indexes (PostgreSQL) / standard indexes (SQLite).
  4. Optionally add missing `analysis_results` indexes (`image_id`, `soil_test_id`).
- **Rollback Plan:** Because all changes are strictly additive (new `soil_samples` table + nullable columns), rollback requires only dropping the new indexes/columns (`ALTER TABLE ... DROP COLUMN IF EXISTS ...`) and `DROP TABLE IF EXISTS soil_samples` after confirming no new paired records depend on them.

---

## 6. API, Schema & Test Impact

- **API & Schemas (`app/schemas.py`, `app/routers/`):**
  - New `SoilSampleIn` / `SoilSampleOut` + `POST /api/fields/{field_id}/soil-samples`.
  - `POST /api/fields/{field_id}/images`: accept optional `soil_sample_id` + `photo_capture_stage`, compute `image_sha256` & `image_dhash`, reject exact duplicates (`HTTP 409`).
  - `POST /api/fields/{field_id}/soil-tests`: accept optional `soil_sample_id`, per-assay methods, `organic_carbon`, `lab_report_id`, `laboratory_name`; keep `verification_status` server-controlled (`user_entered_unverified` / `pending_lab_verification`).
  - New reviewer-only endpoint `POST /api/soil-tests/{id}/review-evidence` (requires `current_farmer.is_reviewer == True`, sets `evidence_review_status`, `evidence_reviewer_id`, `evidence_review_date`, and promotes `verification_status = "laboratory_verified"` only on `EVIDENCE_APPROVED` with non-null `lab_report_id` & `lab_evidence_ref`).
- **Required Tests:**
  - Migration idempotency on legacy SQLite & PostgreSQL schemas with `0` data loss.
  - Multi-image per `SoilSample` linkage (`2+` photos -> `1` `sample_id`).
  - Duplicate SHA-256 upload rejection (`HTTP 409`).
  - Reviewer RBAC enforcement (`403` for non-reviewer, `200` for reviewer when evidence exists, `422` if evidence missing).

---

## 7. Prioritized Implementation Plan

1. **P0 (Models & Migration):** Add `SoilSample` + additive columns/indexes in `app/models.py` and `scripts/migrate_add_sample_identity_and_evidence.py`.
2. **P0 (Image Hashing & Dedup):** Compute `image_sha256` & `image_dhash` in `app/services/storage.py` / `app/routers/images.py`.
3. **P1 (Sample & Evidence Endpoints):** Add `soil-samples` CRUD, `lab_evidence_ref` upload, and `is_reviewer`-gated approval endpoint.
4. **P1 (Verified Export):** Add `scripts/export_verified_paired_dataset.py` exporting only `laboratory_verified` + `EVIDENCE_APPROVED` records.
5. **P2 (Tests & Docs):** Add full integration & migration tests before collecting the `60`-sample Indian pilot.

