# Phase E7.6 – End-to-End Verified Data Collection Workflow Readiness Audit

**Audit Type:** Strictly Read-Only End-to-End Readiness Audit  
**Workflow Evaluated:** `Soil Sample Registration → Raw Soil Image Upload → Laboratory Evidence Upload → Reviewer Approval → Verified Paired Dataset Export`  
**Final Readiness Decision:** **NOT READY END-TO-END (HOLD FOR STAGE A & STAGE B API IMPLEMENTATION)**

---

## 1. Executive Summary

While the PostgreSQL schema (`SoilSample`, `SoilImage`, `SoilTest`, `EvidenceReviewEvent`), laboratory evidence upload (Phase E7.5.2.2), reviewer approval workflow (Phase E7.5.3), and verified paired dataset exporter (Phase E7.5.4) are implemented and verified, **an ordinary farmer cannot complete the end-to-end collection workflow through the API today without manual database intervention**.

Two critical API integration gaps block end-to-end execution:
1. **Stage A (FAIL):** There are **zero API endpoints** to register, list, or retrieve `SoilSample` records (`sample_id`, `collection_linkage_id`).
2. **Stage B (PARTIAL):** Image upload endpoints (`app/routers/images.py`) do **not** accept or validate `soil_sample_id`, `photo_capture_stage` (to block `liquid_extract` and enforce raw-soil stages), or compute/persist `image_sha256` for duplicate detection (`uq_soil_images_sha256`).

---

## 2. Existing Workflow Implementation

- **Database Layer (`app/models.py`, PostgreSQL `soildb`):** All 7 tables (`farmers`, `fields`, `soil_samples`, `soil_images`, `soil_tests`, `analysis_results`, `evidence_review_events`) and partial unique indexes (`uq_soil_images_sha256`, `uq_soil_tests_primary_sample`, `uq_soil_tests_evidence_sha256`) exist with full ORM parity.
- **Evidence & Review Layer (`app/routers/soil_tests.py`, `app/services/auth.py`, `app/services/storage.py`):** Private atomic evidence storage, SHA-256 deduplication, `get_current_reviewer`, anti-self-approval, `approve`/`reject`, `EvidenceReviewEvent` audit trail, and rejected-evidence replacement are complete.
- **Export & Validation Layer (`ml/export_verified_paired_dataset.py`, `ml/validate_paired_soil_dataset.py`):** Deterministic CSV + manifest export and strict dataset validation are complete. Live `soildb` currently yields `0` eligible pairs out of `31` `soil_tests` (expected; `0` `soil_samples` and `0` `laboratory_verified` rows exist).

---

## 3. Stage-by-Stage Audit Results

| Stage | Status | Findings |
| :--- | :--- | :--- |
| **Stage A – Soil Sample Registration** | **FAIL** | `SoilSample` ORM model and PostgreSQL table exist, but **no API endpoints** (`POST /fields/{field_id}/soil-samples`, `GET /fields/{field_id}/soil-samples`, `GET /soil-samples/{id}`) or schemas (`SoilSampleIn`, `SoilSampleOut`) exist. Farmers cannot create `sample_id` or `collection_linkage_id` via the API. |
| **Stage B – Raw Soil Image Upload** | **PARTIAL** | `POST /fields/{field_id}/images`, `POST /images/upload`, and `POST /images/upload-base64` enforce JWT auth, field ownership, size limits, image normalization, and private `GET /images/{id}/file` access. **Missing:** `soil_sample_id` linkage (on upload or pairing), `photo_capture_stage` validation (cannot reject `liquid_extract` at upload time), `image_sha256` computation & `uq_soil_images_sha256` duplicate handling, and capture metadata (`camera_device`, `lighting_condition`, `color_card_present`, `scale_ref_present`). |
| **Stage C – Laboratory Evidence Upload** | **PASS** | `POST /soil-tests/{test_id}/evidence`, `GET /evidence`, and `GET /evidence/file` validate PDF/JPEG/PNG signatures, store files privately and atomically, enforce `uq_soil_tests_evidence_sha256`, validate `soil_sample_id` field ownership, enforce `PENDING_EVIDENCE_REVIEW` + `user_entered_unverified`, and support rejected-evidence replacement. *(Minor: `SoilTestIn` does not yet accept `soil_sample_id`, `organic_carbon`, or per-assay method fields at initial test creation.)* |
| **Stage D – Reviewer Approval** | **PASS** | `get_current_reviewer` (`401`/`403`), `GET /reviewer/evidence/pending` (excludes self-submitted/owned tests), `POST /approve` (anti-self-approval, live SHA-256 check, `with_for_update()` + `populate_existing=True`, atomic `EvidenceReviewEvent`, sets `laboratory_verified`), and `POST /reject` (mandatory reason, never `laboratory_verified`) are all verified. |
| **Stage E – Verified Dataset Export** | **PASS** | `ml/export_verified_paired_dataset.py` enforces all strict eligibility rules, excludes `is_qc_duplicate`, rejects `liquid_extract` images, omits farmer PII, produces deterministic CSV + manifest, and integrates with `ml/validate_paired_soil_dataset.py`. |

---

## 4. API Endpoint Inventory (Relevant Workflow Routes)

- **Auth (`app/routers/auth.py`):** `/auth/register`, `/auth/login`, `/auth/me`, `/auth/google/*` (no self-assignment of `is_reviewer`).
- **Fields (`app/routers/fields.py`):** `POST /fields`, `GET /fields`, `GET /fields/{field_id}`, `GET /fields/{field_id}/stats`, `DELETE /fields/{field_id}`, `POST /fields/{field_id}/claim`.
- **Soil Samples:** **NONE (Missing).**
- **Images (`app/routers/images.py`):** `POST /fields/{field_id}/images`, `POST /images/upload`, `POST /images/upload-base64`, `GET /fields/{field_id}/images`, `GET /images`, `GET /images/{image_id}`, `POST /images/{image_id}/pair-soil-test`, `GET /images/{image_id}/file`, plus preprocess/gradcam/predict routes.
- **Soil Tests, Evidence & Review (`app/routers/soil_tests.py`):** `POST /fields/{field_id}/soil-tests`, `GET /fields/{field_id}/soil-tests`, `GET /soil-tests`, `GET /soil-tests/trends`, `GET /soil-tests/{test_id}`, `GET /soil-tests/{test_id}/advisory`, `POST /soil-tests/{test_id}/evidence`, `GET /soil-tests/{test_id}/evidence`, `GET /soil-tests/{test_id}/evidence/file`, `GET /reviewer/evidence/pending`, `POST /soil-tests/{test_id}/evidence/approve`, `POST /soil-tests/{test_id}/evidence/reject`.
- **Dataset (`app/routers/dataset.py`):** `GET /dataset/status`.

---

## 5. Database Relationship & Integrity Verification (Read-Only)

- **PostgreSQL `soildb` Schema Parity (`Base.metadata` vs `inspect(engine)`):**
  - `missing_tables`: `set()`
  - `extra_tables`: `set()`
  - `col_diffs`: `{}` across all 7 tables.
- **Row Counts:** `analysis_results: 37`, `evidence_review_events: 0`, `farmers: 11`, `fields: 19`, `soil_images: 41`, `soil_samples: 0`, `soil_tests: 31`.
- **`verification_status` Distribution:** `('user_entered_unverified', 20)`, `(None, 11)`.
- **Reviewer Accounts (`is_reviewer = TRUE`):** `0`.
- **Attached Evidence (`lab_evidence_ref IS NOT NULL`):** `0`.
- **Model Checkpoint SHA-256 Hashes (Unchanged):**
  - `models\soil_classifier\best_model.pth`: `9B6B71A141B98E2EC2E7237BBF02A5AD965037B95AD74D77C572887AE1FE7B47`
  - `models\soil_texture_classifier\best_model.pth`: `75F070861CA5175CFC305ED43B9E1C9D9F7165010EA2B508722AC8423C7BD21`
  - `models\npk_deficiency_xgboost\n_model.joblib`: `BBDFFFC28A8A8A0BD7D903020CD1BB8EBA4EAFD840C7B0B55715F227CBE2D991`

---

## 6. Security and Authorization Findings

- **Strong:** JWT authentication, field-ownership IDOR isolation (`404`), non-self-assignable `is_reviewer`, `get_current_reviewer` (`401`/`403`), anti-self-approval (`403`), private evidence directory with traversal guard, and `user_entered_unverified` enforcement on upload/rejection are all solid.
- **Gap:** Without Stage B `image_sha256` persistence and `photo_capture_stage` validation on upload, duplicate images and `liquid_extract` images are only caught downstream at export time rather than rejected or flagged at ingestion time.

---

## 7. Missing Functionality

1. **Soil Sample Registration & Retrieval API (`app/routers/soil_samples.py` or `fields.py`):** `POST /fields/{field_id}/soil-samples`, `GET /fields/{field_id}/soil-samples`, `GET /soil-samples/{sample_id}` with unique `sample_id` & `collection_linkage_id` generation/validation and `409` duplicate handling.
2. **Raw-Soil Image Sample Linkage & Metadata on Upload (`app/routers/images.py`, `app/schemas.py`):** Accept optional/required `soil_sample_id` (verifying same `field_id`), validate `photo_capture_stage` (reject `liquid_extract` from raw-soil linkage or enforce allowlist `pre_bagging_in_situ`, `composite_tray_pre_quartering`, `core_exposed_face`), compute and store `image_sha256` (handling `uq_soil_images_sha256` `IntegrityError` -> `409`), and accept `camera_device`, `lighting_condition`, `color_card_present`, `scale_ref_present`.
3. **SoilTest Creation Convenience (Minor):** Allow optional `soil_sample_id`, `organic_carbon`, and per-assay method fields in `SoilTestIn`.
4. **Frontend / Dashboard UI (`app/static/`):** No UI currently exists for `SoilSample` registration, `photo_capture_stage` selection, or reviewer approval queue.

---

## 8. Existing vs Missing Integration Tests

| # | Proposed Isolated Integration Test Case | Current Coverage |
| :--- | :--- | :--- |
| 1 | Successful sample registration (`POST /fields/{id}/soil-samples`) + duplicate rejection | **MISSING** (no endpoint yet) |
| 2 | Raw-soil image upload, `soil_sample_id` linkage, `photo_capture_stage` validation & `image_sha256` dedup | **MISSING** (no sample/stage/hash on upload) |
| 3 | Laboratory evidence upload (`PDF`/`JPEG`/`PNG`) | **EXISTS** (`tests/test_lab_evidence_upload.py`) |
| 4 | Unauthorized reviewer access rejection (`401`/`403`) | **EXISTS** (`tests/test_lab_evidence_review.py`) |
| 5 | Self-approval / own-field rejection (`403`) | **EXISTS** (`tests/test_lab_evidence_review.py`) |
| 6 | Successful reviewer approval (`laboratory_verified` + `EVIDENCE_APPROVED` + `EvidenceReviewEvent`) | **EXISTS** (`tests/test_lab_evidence_review.py`) |
| 7 | Rejection & replacement workflow preserving audit history | **EXISTS** (`tests/test_lab_evidence_review.py`) |
| 8 | Successful verified dataset export + `validate_paired_csv()` | **EXISTS** (`tests/test_verified_paired_dataset_exporter.py` — isolated from API) |
| 9 | Export exclusion of pending/rejected evidence | **EXISTS** (`tests/test_verified_paired_dataset_exporter.py`) |
| 10 | Hash mismatch & broken-linkage rejection | **EXISTS** (split across review & exporter tests) |
| 11 | **True end-to-end API-to-Exporter integration test** (Sample API → Image API → SoilTest + Evidence API → Reviewer Approve API → Exporter → `validate_paired_csv()`) + DB preservation | **MISSING** (blocked by Gaps #1 & #2) |

---

## 9. Prioritized Implementation Plan

1. **P0 — Soil Sample Registration API:** Implement `SoilSampleIn`/`SoilSampleOut` and `POST /fields/{field_id}/soil-samples`, `GET /fields/{field_id}/soil-samples`, `GET /soil-samples/{sample_id}` with field ownership checks and `409` on duplicate `sample_id`/`collection_linkage_id`.
2. **P0 — Image Upload Sample Linkage, Capture-Stage Validation & SHA-256 Deduplication:** Update `app/routers/images.py` and `ImageOut` to accept `soil_sample_id` (same-field check), validate `photo_capture_stage`, compute `image_sha256` (handling `uq_soil_images_sha256` `IntegrityError` → `409`), and store capture metadata.
3. **P1 — True End-to-End Integration Test Suite:** Add `tests/test_end_to_end_verified_collection.py` exercising all 11 test cases from Sample registration API through `export_verified_paired_dataset()` and `validate_paired_csv()` on isolated DB/storage.
4. **P2 — Optional `SoilTestIn` & Reviewer/Collection UI:** Expose `soil_sample_id`/`organic_carbon`/per-assay methods in `SoilTestIn` and add frontend collection/review forms in `app/static/`.

---

## 10. Risks and Recommendations

- **Risk:** Attempting live field collection before P0 #1 and #2 are implemented will produce `SoilImage`s with `soil_sample_id = NULL`, `photo_capture_stage = NULL`, and `image_sha256 = NULL`, which the exporter will rightly reject.
- **Recommendation:** Implement P0 #1, P0 #2, and P1 #3 in the next implementation phase (E7.6.1) before beginning live Indian paired soil collection.

---

## 11. Final Readiness Decision

**NOT READY END-TO-END — Hold live collection until P0 Stage A (`SoilSample` API) and Stage B (`SoilImage` sample-linkage, capture-stage validation, and SHA-256 deduplication) are implemented and verified by a true end-to-end API-to-exporter integration test.**

