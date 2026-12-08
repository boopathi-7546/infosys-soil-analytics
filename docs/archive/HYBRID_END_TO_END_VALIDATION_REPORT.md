# Hybrid End-to-End Validation Report (Phase 5)

**Date:** 2026-12-08  
**Test Suite:** `tests/test_end_to_end_verified_collection.py` + `tests/test_soil_samples_api.py` + `tests/test_raw_soil_image_upload_integration.py` + `tests/test_lab_evidence_upload.py` + `tests/test_lab_evidence_review.py` + `tests/test_verified_paired_dataset_exporter.py`

---

## 1. End-to-End 12-Step Verified Workflow Coverage

`test_full_12_step_verified_collection_to_export_and_advisory_workflow` verified on an isolated SQLite DB & temporary storage:
1. Farmer & independent reviewer registration (`POST /api/auth/register`).
2. Field registration (`POST /api/fields`).
3. Physical `SoilSample` registration (`POST /api/soil-samples`).
4. Raw-soil image upload linked to `SoilSample` (`POST /api/fields/{fid}/images`, `photo_capture_stage=pre_bagging_in_situ`, `image_sha256` persisted).
5. Lab measurement entry (`POST /api/fields/{fid}/soil-tests`, defaults to `user_entered_unverified`).
6. Private PDF lab evidence upload (`POST /api/soil-tests/{st_id}/evidence`, `PENDING_EVIDENCE_REVIEW`).
7. Verification that unapproved evidence yields `eligible_count == 0` in `export_verified_paired_dataset()`.
8. Independent reviewer approval (`POST /api/soil-tests/{st_id}/evidence/approve` → `laboratory_verified` + `EVIDENCE_APPROVED` + `EvidenceReviewEvent`).
9. Verified dataset export (`eligible_count == 1`).
10. Strict CSV validation (`validate_paired_csv()` → `evidence_approved_pairs == 1`).
11. Advisory & prediction output (`GET /api/soil-tests/{st_id}/advisory` → `200 OK`).

---

## 2. Negative, Security, Concurrency & Rollback Validation

- **Invalid formats & oversized files:** Verified (`422`, `413`).
- **Duplicate image & evidence SHA-256 (including real PostgreSQL concurrency):** Verified (`[201, 409]`).
- **Incorrect sample linkage, `liquid_extract` rejection, & cross-field ownership:** Verified (`404`, `422`).
- **Invalid nutrient units & missing lab values:** Verified (`422` & exporter/validator exclusion).
- **Unapproved evidence & status tampering:** Ignored on upload (`PENDING_EVIDENCE_REVIEW`, `user_entered_unverified`), excluded from export.
- **Unauthorized access & anti-self-approval:** Verified (`401`, `403`, `404` IDOR).
- **DB transaction rollback & atomic file cleanup:** Verified on both SQLite and PostgreSQL.

