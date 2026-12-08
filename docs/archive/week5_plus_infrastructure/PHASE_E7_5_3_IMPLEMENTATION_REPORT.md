# Phase E7.5.3 – Reviewer Authorization and Evidence Approval Implementation Report

**Status:** COMPLETE — Verified & Ready for Review  
**References:**
- `PHASE_E7_5_3_REVIEWER_APPROVAL_DESIGN.md`
- `PHASE_E7_5_3_1_FINAL_REVIEWER_DESIGN_AUDIT.md`

---

## 1. Summary

Phase E7.5.3 implements server-enforced reviewer authorization (`get_current_reviewer`), an immutable append-only audit trail (`EvidenceReviewEvent` / `evidence_review_events`), reviewer inspection and pending-queue endpoints, atomic `approve` / `reject` workflows with anti-self-approval and live disk SHA-256 verification, and rejected-evidence replacement preserving historical audit events and files.

---

## 2. Files Changed

| File | Change Type | Summary |
| :--- | :--- | :--- |
| `app/services/auth.py` | Modified | Added `get_current_reviewer` wrapping `get_current_farmer` (`401` unauthenticated, `403` when `is_reviewer` is false). |
| `app/models.py` | Modified | Added `EvidenceReviewEvent` (`evidence_review_events` table) and `SoilTest.review_events` relationship. |
| `app/schemas.py` | Modified | Added `EvidenceRejectIn`, `EvidenceReviewEventOut`, `EvidenceReviewOut`, and `PendingEvidenceItemOut`. |
| `app/routers/soil_tests.py` | Modified | Added `GET /reviewer/evidence/pending`, `POST /soil-tests/{test_id}/evidence/approve`, `POST /soil-tests/{test_id}/evidence/reject`; enabled authorized reviewer read access on `GET /soil-tests/{test_id}/evidence` and `GET /soil-tests/{test_id}/evidence/file` while preserving `404` IDOR isolation; enabled rejected-evidence replacement on `POST /soil-tests/{test_id}/evidence`. |
| `scripts/migrate_add_evidence_review_events.py` | Created | Idempotent additive migration creating `evidence_review_events` and its indexes. |
| `scripts/rollback_evidence_review_events.py` | Created | Safe rollback script dropping only `evidence_review_events` and its indexes. |
| `tests/test_lab_evidence_review.py` | Created | Added 8 tests covering 401/403/IDOR, anti-self-approval, queue filtering, approval + live SHA-256 verification, rejection + replacement + audit preservation, commit-failure atomicity, migration idempotency/rollback, and real PostgreSQL concurrent approve/reject serialization. |

---

## 3. Migration & PostgreSQL Schema Parity

- **Migration Executed:** `.\venv\Scripts\python.exe scripts\migrate_add_evidence_review_events.py` (run twice consecutively; both exited with code `0`, confirming idempotency).
- **PostgreSQL `soildb` Schema Parity (`Base.metadata` vs `inspect(engine)`):**
  - `missing_tables`: `set()`
  - `extra_tables`: `set()`
  - `column_diffs`: `{}` across all 7 tables (`analysis_results`, `evidence_review_events`, `farmers`, `fields`, `soil_images`, `soil_samples`, `soil_tests`).

---

## 4. Endpoint Behavior

1. **`GET /reviewer/evidence/pending` (`get_current_reviewer`):**
   - Lists `PENDING_EVIDENCE_REVIEW` items with attached evidence, excluding tests submitted by (`evidence_submitted_by_farmer_id == reviewer.id`) or owned by (`Field.farmer_id == reviewer.id`) the reviewer.
2. **`GET /soil-tests/{test_id}/evidence` & `/evidence/file`:**
   - Accessible to the field owner OR an authorized reviewer (`is_reviewer == True`); all other ordinary farmers receive `404`.
3. **`POST /soil-tests/{test_id}/evidence/approve` (`get_current_reviewer`):**
   - Locks `SoilTest` via `with_for_update()` (PostgreSQL) + `.execution_options(populate_existing=True)`.
   - Verifies evidence exists (`404`), metadata completeness (`409`), anti-self-approval (`403`), `PENDING_EVIDENCE_REVIEW` status (`409`), disk readability (`404`), and live disk SHA-256 match against `evidence_sha256` (`409`).
   - Atomically sets `evidence_review_status="EVIDENCE_APPROVED"`, `verification_status="laboratory_verified"`, `evidence_reviewer_id`, `evidence_review_date`, `rejection_reason=None`, and inserts an `EvidenceReviewEvent`.
4. **`POST /soil-tests/{test_id}/evidence/reject` (`get_current_reviewer`):**
   - Requires non-blank `rejection_reason` (`422` if blank).
   - Enforces the same reviewer auth, anti-self-approval (`403`), and pending-only (`409`) checks.
   - Atomically sets `evidence_review_status="EVIDENCE_REJECTED"`, `rejection_reason`, `evidence_reviewer_id`, `evidence_review_date`, keeps `verification_status="user_entered_unverified"` (never `laboratory_verified`), and inserts an `EvidenceReviewEvent`.
5. **Rejected Evidence Replacement (`POST /soil-tests/{test_id}/evidence`):**
   - Permitted only when `lab_evidence_ref is None` or `evidence_review_status == "EVIDENCE_REJECTED"` (`409` on `PENDING_EVIDENCE_REVIEW` or `EVIDENCE_APPROVED`).
   - Enforces `uq_soil_tests_evidence_sha256` (requiring a newly corrected file), preserves prior `EvidenceReviewEvent` rows and prior files on disk, and resets `SoilTest` to `PENDING_EVIDENCE_REVIEW` and `user_entered_unverified`.

---

## 5. Test Results

- **Targeted Reviewer, Upload, Verification & Dataset-Collection Suite:**
  `.\venv\Scripts\python.exe -m pytest tests/test_lab_evidence_review.py tests/test_lab_evidence_upload.py tests/test_soil_test_verification_security.py tests/test_ml_data_collection.py -v`
  - Result: **`24 passed, 4 warnings in 13.73s`**
  - Real PostgreSQL concurrency test (`test_postgresql_concurrent_approve_and_reject_serialize`) verified simultaneous approve/reject returns `[200, 409]` with exactly 1 `EvidenceReviewEvent`.
- **Full Test Suite:**
  `.\venv\Scripts\python.exe -m pytest -q`
  - Result: **`248 passed, 43 warnings in 120.95s (0:02:00)`**

---

## 6. Database & Checkpoint Preservation

- **PostgreSQL `soildb` Row Counts:**
  - `analysis_results`: `37`
  - `evidence_review_events`: `0`
  - `farmers`: `11`
  - `fields`: `19`
  - `soil_images`: `41`
  - `soil_samples`: `0`
  - `soil_tests`: `31`
- **`verification_status` Distribution on `soil_tests`:**
  - `('user_entered_unverified', 20)`
  - `(None, 11)`
- **Model Checkpoint SHA-256 Hashes (Unchanged):**
  - `models\soil_classifier\best_model.pth`: `9B6B71A141B98E2EC2E7237BBF02A5AD965037B95AD74D77C572887AE1FE7B47`
  - `models\soil_texture_classifier\best_model.pth`: `75F070861CA5175CFC305ED43B9E1C9D9F7165010EA2B508722AC8423C7BD21`
  - `models\npk_deficiency_xgboost\n_model.joblib`: `BBDFFFC28A8A8A0BD7D903020CD1BB8EBA4EAFD840C7B0B55715F227CBE2D991`

---

## 7. Limitations & Remaining Risks

1. **Reviewer Provisioning CLI:** `Farmer.is_reviewer` must still be granted directly in the database/admin script (no public or admin API endpoint was added in E7.5.3, by design).
2. **Audit Retention on Hard Delete:** `evidence_review_events.soil_test_id` uses `ON DELETE CASCADE`; if `SoilTest` deletion is ever exposed to users, soft-deletion should be used to retain audit history.
3. **Dataset Export Pipeline:** `ml/validate_paired_soil_dataset.py` compatibility is preserved (`laboratory_verified` + `EVIDENCE_APPROVED` + reviewer + review date); exporting DB records to the paired training CSV remains a separate downstream step.

