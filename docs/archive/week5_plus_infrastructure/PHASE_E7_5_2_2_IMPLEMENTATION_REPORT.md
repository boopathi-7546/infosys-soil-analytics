# Phase E7.5.2.2 – Secure Evidence Storage Reliability Implementation Report

**Status:** COMPLETE — Ready for Phase E7.5.3 (Reviewer Approval Workflow)  
**Reference Design:** `PHASE_E7_5_2_2_FINAL_STORAGE_DESIGN_REVIEW.md`

---

## 1. Summary

Phase E7.5.2.2 replaces the mutable `.evidence_registry.json` metadata store with PostgreSQL-backed evidence metadata and atomic, request-scoped private filesystem storage, resolving all concurrency, split-brain, and crash-recovery risks identified in the Phase E7.5.2 review.

During real PostgreSQL concurrency testing (`test_postgresql_concurrent_duplicate_sha256_and_winner_file_preserved`), we also caught and fixed a SQLAlchemy identity-map staleness bug: `SELECT ... FOR UPDATE` on `SoilTest` now uses `.execution_options(populate_existing=True)` so a concurrent request waiting on a row lock refreshes `lab_evidence_ref` from PostgreSQL instead of reading a stale cached `None` from the session identity map.

---

## 2. Files Changed

| File | Change Type | Summary |
| :--- | :--- | :--- |
| `app/models.py` | Modified | Added 5 nullable columns to `SoilTest` (`evidence_sha256`, `evidence_content_type`, `evidence_size_bytes`, `evidence_submitted_by_farmer_id`, `evidence_submitted_at`), `ix_soil_tests_evidence_sha256`, and partial unique index `uq_soil_tests_evidence_sha256` (`WHERE evidence_sha256 IS NOT NULL`). |
| `scripts/migrate_add_evidence_metadata_columns.py` | Created | Idempotent additive migration adding the 5 columns and 2 indexes on `soil_tests` (PostgreSQL + SQLite compatible). |
| `scripts/rollback_evidence_metadata_columns.py` | Created | Safe rollback script dropping only `uq_soil_tests_evidence_sha256`, `ix_soil_tests_evidence_sha256`, and the 5 additive columns. |
| `app/services/storage.py` | Modified | Updated `save_evidence()` to use unique `<field_id>/<uuid4().hex>.<ext>` paths, temp-file writes (`.tmp_<uuid>.<ext>`), `os.fsync()`, atomic `os.replace()`, and temp cleanup on failure; updated `delete_evidence()` to log `OSError` warnings without masking caller exceptions; retired `.evidence_registry.json` writes while preserving read-only `get_legacy_evidence_metadata_by_ref()`. |
| `app/routers/soil_tests.py` | Modified | Updated `POST /soil-tests/{test_id}/evidence` to validate before locking, write atomically, acquire `with_for_update()` + `populate_existing=True` only for the short DB critical section, handle `IntegrityError` (`409`) and rollback + request-scoped file cleanup; added `normalize_evidence_review_status()` (`APPROVED` → `EVIDENCE_APPROVED`, `REJECTED` → `EVIDENCE_REJECTED`); added `X-Content-Type-Options: nosniff` and `Content-Disposition: attachment` on `GET /soil-tests/{test_id}/evidence/file`. |
| `tests/test_lab_evidence_upload.py` | Modified | Expanded from 3 to 10 tests covering temp cleanup, DB rollback + file deletion, non-masking cleanup failure, missing file/metadata & legacy registry fallback, status tampering & aliases, migration idempotency/preservation, and real PostgreSQL concurrent duplicate SHA-256 & row-lock tests. |

---

## 3. Migration & PostgreSQL Schema Parity

- **Migration Executed:** `.\venv\Scripts\python.exe scripts\migrate_add_evidence_metadata_columns.py` (run twice consecutively; both exited with code `0`, confirming idempotency).
- **Schema Parity Verified on `soildb`:**
  - `soil_tests` columns added:
    - `evidence_sha256`: `VARCHAR(64)`
    - `evidence_content_type`: `VARCHAR(64)`
    - `evidence_size_bytes`: `INTEGER`
    - `evidence_submitted_by_farmer_id`: `INTEGER` (FK → `farmers.id`, `ON DELETE SET NULL`)
    - `evidence_submitted_at`: `TIMESTAMP` (with time zone)
  - `soil_tests` indexes added:
    - `ix_soil_tests_evidence_sha256` (`unique=False`)
    - `uq_soil_tests_evidence_sha256` (`unique=True`, `postgresql_where=(evidence_sha256 IS NOT NULL)`)

---

## 4. Database & Checkpoint Preservation Checks

- **PostgreSQL `soildb` Row Counts (Before = After):**
  - `analysis_results`: `37`
  - `farmers`: `11`
  - `fields`: `19`
  - `soil_images`: `41`
  - `soil_samples`: `0`
  - `soil_tests`: `31`
- **`verification_status` Distribution on `soil_tests` (Before = After):**
  - `('user_entered_unverified', 20)`
  - `(None, 11)`
- **Existing `lab_evidence_ref` Count:** `0` (all pre-existing rows preserved untouched).
- **Model Checkpoint SHA-256 Hashes (Before = After):**
  - `models\soil_classifier\best_model.pth`: `9B6B71A141B98E2EC2E7237BBF02A5AD965037B95AD74D77C572887AE1FE7B47`
  - `models\soil_texture_classifier\best_model.pth`: `75F070861CA5175CFC305ED43B9E1C9D9F7165010EA2B508722AC8423C7BD21`
  - `models\npk_deficiency_xgboost\n_model.joblib`: `BBDFFFC28A8A8A0BD7D903020CD1BB8EBA4EAFD840C7B0B55715F227CBE2D991`

---

## 5. Test Results

- **Targeted Evidence, Migration, Concurrency & Verification Security Suite:**
  `.\venv\Scripts\python.exe -m pytest tests/test_lab_evidence_upload.py tests/test_soil_test_verification_security.py -v`
  - Result: **`13 passed, 4 warnings in 5.04s`**
  - Includes real PostgreSQL concurrency test (`test_postgresql_concurrent_duplicate_sha256_and_winner_file_preserved`) verifying:
    1. Concurrent identical SHA-256 uploads return `[201, 409]` and the losing upload does **not** delete the winning upload's file.
    2. Concurrent distinct uploads to the same `SoilTest` serialize via `SELECT ... FOR UPDATE` + `populate_existing=True` and return `[201, 409]`.
- **Full Test Suite:**
  `.\venv\Scripts\python.exe -m pytest -q`
  - Result: **`240 passed, 43 warnings in 115.32s (0:01:55)`**

---

## 6. Remaining Limitations

1. **No Reviewer Approval Endpoint Yet:** Deferred to Phase E7.5.3; uploaded evidence remains `PENDING_EVIDENCE_REVIEW` and `verification_status` remains `user_entered_unverified`.
2. **One Primary Evidence Document per `SoilTest`:** Storing evidence metadata on `SoilTest` supports 1:1 attachment; supporting multiple evidence files per `SoilTest` in the future would require a child `soil_test_evidence` table.
3. **Orphan File Sweep Not Automated:** If a `SIGKILL` occurs between `os.replace()` and `db.commit()`, the unreferenced UUID file remains inert on disk until swept by an offline maintenance script.

---

## 7. Final Status

**Phase E7.5.2.2 is COMPLETE and verified.** All Phase E7.5.2 storage reliability blockers are resolved; the system is ready for Phase E7.5.3.

