# Phase F1 – Verified Indian Soil Data Collection Framework Report

**Status:** COMPLETE — Protocol, Templates, Data Quality Validator, and Tests Verified  
**Note:** Zero genuine paired samples have been collected yet; all template rows are illustrative examples only.

---

## 1. Existing Infrastructure Audit

All backend collection, verification, and export components are operational and reused without schema duplication:
- **Sample Registration:** `POST /api/soil-samples`, `GET /api/soil-samples`, `GET /api/soil-samples/{ref}` (`app/routers/soil_samples.py`).
- **Raw-Soil Image Upload:** `POST /api/fields/{field_id}/images`, `POST /api/images/upload`, `POST /api/images/upload-base64` (`app/routers/images.py`) enforcing `soil_sample_id`, raw-soil `photo_capture_stage` (blocking `liquid_extract`), and `uq_soil_images_sha256`.
- **Lab Measurements & Private Evidence:** `POST /api/fields/{field_id}/soil-tests` and `POST /api/soil-tests/{test_id}/evidence` (`app/routers/soil_tests.py`) enforcing `user_entered_unverified`, `PENDING_EVIDENCE_REVIEW`, atomic storage, and `uq_soil_tests_evidence_sha256`.
- **Independent Reviewer Approval:** `get_current_reviewer`, `GET /api/reviewer/evidence/pending`, `POST /api/soil-tests/{test_id}/evidence/approve`, `POST /api/soil-tests/{test_id}/evidence/reject`, and immutable `EvidenceReviewEvent` (`evidence_review_events`).
- **Dataset Export & Validation:** `ml/export_verified_paired_dataset.py` and `ml/validate_paired_soil_dataset.py`.

---

## 2. Collection Protocol (`INDIAN_SOIL_SAMPLE_COLLECTION_PROTOCOL.md`)

Defines:
- **Sampling Methodology:** Farm/field IDs, GPS, `collection_date`, `sample_depth_cm`, crop type/stage, zig-zag composite sampling, physical bag tagging (`IN-TN-FARM001-SAMPLE001`), and lab intake linkage.
- **Image Capture Requirements:** Pre-processing raw-soil photography only (`pre_bagging_in_situ`, `composite_tray_pre_quartering`, `core_exposed_face`; `liquid_extract` prohibited), lighting/camera/color-card/scale metadata, and unedited original files.
- **Laboratory Measurements:** Required N, P, K, pH, moisture, organic carbon/matter, optional EC/texture/bulk density, explicit extraction methods (`Alkaline KMnO4`, `Olsen P`, `NH4OAc K`, `Walkley-Black`), units, `laboratory_name`, `lab_report_id`, and `test_date`.
- **Verification & Future Hybrid Plan:** Independent reviewer approval (`EVIDENCE_APPROVED` + `laboratory_verified`), farm-grouped splits, 3-way comparison (Image-only vs Structured-only vs Hybrid Fusion), and SHAP (XGBoost) + Grad-CAM/ablation explainability.

---

## 3. CSV & Checklist Templates (`templates/`)

All examples use `IN-TN-FARM001-SAMPLE001` and are explicitly labeled as illustrative only:
1. `templates/indian_soil_sample_collection_template.csv`
2. `templates/indian_soil_lab_measurement_template.csv`
3. `templates/indian_soil_image_metadata_template.csv`
4. `templates/indian_soil_farm_metadata_template.csv`
5. `templates/indian_soil_collection_checklist.md`

---

## 4. Data Quality Validator (`ml/validate_indian_soil_collection_data.py`)

Validates multi-table collection CSVs (`farms`, `samples`, `images`, `labs`) and emits a machine-readable JSON report (`--output-json`):
- Required columns & non-blank metadata.
- Unique `sample_id` and `collection_linkage_id`.
- Duplicate `image_sha256` and `lab_evidence_sha256` detection.
- Missing/out-of-range lab values and unsupported NPK, bulk density, or EC units.
- Sample-to-image and sample-to-lab foreign-key & `(farm_id, field_id)` consistency; rejects `liquid_extract`.
- Enforces `verification_status == "laboratory_verified"` and `evidence_review_status == "EVIDENCE_APPROVED"` with reviewer & date (never auto-upgrades unverified records).
- Farm-level, sample-level, and image-hash split leakage detection.

---

## 5. Data Integrity Strategy

- Deduplicates on `image_sha256`, `lab_evidence_sha256`, `sample_id`, and `collection_linkage_id`.
- Enforces farm-grouped (`farm_id`) train/validation/test splits so all records from one farm remain in a single split.
- Isolates raw-soil photos from `liquid_extract` images and excludes unverified/unapproved records from ground truth.

---

## 6. Testing Results

- **Targeted Validator Tests (`.\venv\Scripts\python.exe -m pytest tests/test_indian_soil_collection_validator.py -v`):**
  - **`4 passed, 3 warnings in 0.64s`** (valid bundle, duplicate sample/image/evidence hashes, missing values/invalid units/broken linkages/`liquid_extract`, unverified template non-upgrade & farm-level split leakage).
- **Full Test Suite (`.\venv\Scripts\python.exe -m pytest -q`):**
  - **`259 passed, 43 warnings in 176.61s (0:02:56)`**

---

## 7. Files Created or Modified

- `INDIAN_SOIL_SAMPLE_COLLECTION_PROTOCOL.md` (created)
- `templates/indian_soil_sample_collection_template.csv` (created)
- `templates/indian_soil_lab_measurement_template.csv` (created)
- `templates/indian_soil_image_metadata_template.csv` (created)
- `templates/indian_soil_farm_metadata_template.csv` (created)
- `templates/indian_soil_collection_checklist.md` (created)
- `ml/validate_indian_soil_collection_data.py` (created)
- `tests/test_indian_soil_collection_validator.py` (created)
- `PHASE_F1_INDIAN_SOIL_COLLECTION_FRAMEWORK_REPORT.md` (created)

---

## 8. Existing Data & Checkpoint Preservation Verification

- **PostgreSQL `soildb` Row Counts (Preserved):** `analysis_results: 39`, `evidence_review_events: 0`, `farmers: 11`, `fields: 19`, `soil_images: 42`, `soil_samples: 0`, `soil_tests: 32`.
- **`verification_status` Distribution (Preserved):** `('user_entered_unverified', 21)`, `(None, 11)`.
- **Model Checkpoint SHA-256 Hashes (Unchanged):**
  - `models\soil_classifier\best_model.pth`: `9B6B71A141B98E2EC2E7237BBF02A5AD965037B95AD74D77C572887AE1FE7B47`
  - `models\soil_texture_classifier\best_model.pth`: `75F070861CA5175CFC305ED43B9E1C9D9F7165010EA2B508722AC8423C7BD21`
  - `models\npk_deficiency_xgboost\n_model.joblib`: `BBDFFFC28A8A8A0BD7D903020CD1BB8EBA4EAFD840C7B0B55715F227CBE2D991`

---

## 9. Remaining Limitations

1. **`0` genuine paired Indian samples collected so far** (templates and validator are ready; field collection has not yet started).
2. `Farmer.is_reviewer` provisioning (`0` reviewers currently in `soildb`) must be granted server-side to independent reviewers before live approvals.

---

## 10. Exact Next Steps for Collecting the First 50 Genuine Paired Samples

1. Provision `>= 1–2` independent reviewer accounts (`is_reviewer = TRUE`) in `soildb`.
2. Onboard `>= 10–15` Indian farms/fields across diverse soil zones with farmer consent.
3. For each of `>= 50` physical samples (`IN-<STATE>-FARM###-SAMPLE###`):
   - Register sample via `POST /api/soil-samples`.
   - Capture and upload raw-soil photo (`pre_bagging_in_situ` / `composite_tray_pre_quartering` / `core_exposed_face`) via `POST /api/fields/{field_id}/images`.
   - Enter lab assay values + units/methods via `POST /api/fields/{field_id}/soil-tests` and upload original PDF/image lab report via `POST /api/soil-tests/{test_id}/evidence`.
   - Have an independent reviewer verify and approve via `POST /api/soil-tests/{test_id}/evidence/approve`.
4. Validate exported/collected records with `python -m ml.validate_indian_soil_collection_data` and `python -m ml.export_verified_paired_dataset`, then run grouped 3-way experiments (`ml/train_fusion_model.py`, `ml/evaluate_hybrid_fusion.py`).

