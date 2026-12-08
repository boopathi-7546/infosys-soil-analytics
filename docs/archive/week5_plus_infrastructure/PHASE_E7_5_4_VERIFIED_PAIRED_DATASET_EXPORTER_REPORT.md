# Phase E7.5.4 – Verified Paired Soil Dataset Exporter Report

**Status:** COMPLETE — Verified & Ready  
**Dataset Version:** `e7.5.4-v1`

---

## 1. Architecture & Changed Files

| File | Change Type | Summary |
| :--- | :--- | :--- |
| `ml/export_verified_paired_dataset.py` | Created | Deterministic, read-only exporter (`export_verified_paired_dataset()`, CLI `python -m ml.export_verified_paired_dataset`) producing a validated CSV and companion `_manifest.json` without mutating PostgreSQL or overwriting existing files unless `--overwrite` is passed. |
| `tests/test_verified_paired_dataset_exporter.py` | Created | Unit and live PostgreSQL integration tests covering all eligibility rules, exclusions, deduplication, QC duplicate handling, cross-farm rejection, PII omission, determinism, validator integration, and DB preservation. |
| `reports/phase_e7_5_4_export/verified_paired_soil_dataset.csv` | Generated | Live PostgreSQL `soildb` export (header-only; `0` eligible pairs). |
| `reports/phase_e7_5_4_export/verified_paired_soil_dataset_manifest.json` | Generated | Manifest recording `csv_sha256`, `source_db_counts`, `excluded_counts`, and `validator_summary`. |

---

## 2. Strict Eligibility Rules Implemented

A `SoilTest` row is exported **only** when all conditions hold:
1. `is_qc_duplicate` is `False` (QC splits are excluded from primary training rows and counted separately in `qc_duplicate_count`).
2. `verification_status == "laboratory_verified"`.
3. `evidence_review_status == "EVIDENCE_APPROVED"`.
4. `evidence_reviewer_id` and `evidence_review_date` are non-null (exported as `reviewer_<id>` without PII).
5. `lab_report_id`, `laboratory_name`, `lab_evidence_ref`, and `evidence_sha256` are non-empty, the evidence file exists on disk (`storage.read_evidence`), and its live SHA-256 matches `evidence_sha256`.
6. `soil_sample_id` links to a valid `SoilSample` on the **same** `field_id` with non-empty `sample_id` and `collection_linkage_id`.
7. Laboratory N, P, K, pH, and moisture are finite and within valid physical bounds, and NPK units belong to `{"kg/ha", "mg/kg", "ppm"}`.
8. At least one valid raw-soil `SoilImage` exists on the same `SoilSample` and `field_id`, with `photo_capture_stage` in `{"pre_bagging_in_situ", "composite_tray_pre_quartering", "core_exposed_face"}` (liquid-extract images are rejected), readable on disk (`storage.read_image`), and matching `image_sha256`.
9. Deduplication: enforces uniqueness across `sample_id`, `collection_linkage_id`, `evidence_sha256`, and `image_sha256`.

---

## 3. Export Schema

- **Columns (`45` total):** `sample_id`, `collection_linkage_id`, `farm_group_id`, `farmer_id`, `field_id`, `soil_test_id`, `image_id`, `image_path`, `image_filename`, `image_sha256`, `photo_capture_stage`, `lab_report_id`, `lab_evidence_ref`, `lab_evidence_sha256`, `evidence_review_status`, `verification_status`, `evidence_reviewer`, `evidence_review_date`, `collection_date`, `sample_depth_cm`, `latitude`, `longitude`, `nitrogen`, `nitrogen_unit`, `phosphorus`, `phosphorus_unit`, `potassium`, `potassium_unit`, `ph`, `organic_matter`, `organic_carbon`, `moisture`, `soil_texture`, `bulk_density`, `bulk_density_unit`, `testing_method`, `n_method`, `p_method`, `k_method`, `ph_method`, `oc_method`, `moisture_method`, `laboratory_name`, `target_label`, `data_source`.
- **PII Protection:** Sensitive farmer attributes (`full_name`, `email`, `farmer_name`, `hashed_password`, `google_id`, `avatar_url`) are omitted; `farm_group_id` uses `field.farm_id` or `farmer_<id>` for grouped cross-validation.
- **Validator Integration:** Automatically invokes `ml.validate_paired_soil_dataset.validate_paired_csv()` when `eligible_pair_count > 0` without weakening any gate.

---

## 4. Live PostgreSQL Export & Exclusion Statistics

Command: `.\venv\Scripts\python.exe -m ml.export_verified_paired_dataset --output-csv reports\phase_e7_5_4_export\verified_paired_soil_dataset.csv --overwrite`

- **`eligible_count`:** **`0`** (no fabricated or unverified records exported)
- **`excluded_counts`:** `{"not_laboratory_verified": 31}`
- **`source_db_counts`:** `farmers: 11`, `fields: 19`, `soil_samples: 0`, `soil_images: 41`, `soil_tests: 31`, `analysis_results: 37`, `evidence_review_events: 0`
- **`csv_sha256`:** `7994b44ef3df9e747464dc7a86663c5d9d7a4750b882858cb27bc4f3a91d8504`

---

## 5. Test Results & Reproducibility

- **Exporter Tests (`tests/test_verified_paired_dataset_exporter.py`):** **`2 passed`** (validated synthetic SQLite fixture + live PostgreSQL read-only export).
  - Verified identical `csv_sha256` across repeated deterministic exports, `FileExistsError` overwrite guard, all 11 exclusion categories, PII omission, zero DB mutation, and `validate_paired_csv()` acceptance of approved rows.
- **Full Test Suite (`.\venv\Scripts\python.exe -m pytest -q`):** **`250 passed, 43 warnings in 120.08s (0:02:00)`**.

---

## 6. Database & Checkpoint Preservation

- **PostgreSQL `soildb` Row Counts (Unchanged):** `analysis_results: 37`, `evidence_review_events: 0`, `farmers: 11`, `fields: 19`, `soil_images: 41`, `soil_samples: 0`, `soil_tests: 31`.
- **`verification_status` Distribution (Unchanged):** `('user_entered_unverified', 20)`, `(None, 11)`.
- **Model Checkpoint SHA-256 Hashes (Unchanged):**
  - `models\soil_classifier\best_model.pth`: `9B6B71A141B98E2EC2E7237BBF02A5AD965037B95AD74D77C572887AE1FE7B47`
  - `models\soil_texture_classifier\best_model.pth`: `75F070861CA5175CFC305ED43B9E1C9D9F7165010EA2B508722AC8423C7BD21`
  - `models\npk_deficiency_xgboost\n_model.joblib`: `BBDFFFC28A8A8A0BD7D903020CD1BB8EBA4EAFD840C7B0B55715F227CBE2D991`

---

## 7. Remaining Limitations

1. **Zero Live Eligible Pairs in `soildb`:** As expected, `soildb` currently contains `0` `soil_samples` and `0` `laboratory_verified` + `EVIDENCE_APPROVED` records; real paired collection must be ingested and reviewer-approved before hybrid model training can run.
2. **Optional Fields (`soil_texture`, `bulk_density`):** `SoilTest` does not currently store `soil_texture` as a column; `target_label` is deterministically derived from verified NPK values using Indian SHC thresholds.

