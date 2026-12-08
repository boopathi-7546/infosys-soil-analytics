# Phase E7.5.2.2 – Final Storage Design Safety Review

**Review Type:** Read-Only Pre-Implementation Approval Gate  
**Reviewed Document:** `PHASE_E7_5_2_1_STORAGE_RELIABILITY_REMEDIATION_DESIGN.md`  
**Decision:** **APPROVED WITH REQUIRED CORRECTIONS** (incorporate the 3 design corrections below during implementation; no further design cycle needed)

---

## 1. Concurrent Upload Safety Analysis

### Scenario
Upload A and Upload B submit identical evidence bytes concurrently, compute the same SHA-256, and race to commit. Upload A commits; Upload B hits `IntegrityError` on `uq_soil_tests_evidence_sha256`.

### Storage-Path Strategy Evaluation

| Strategy | Concurrent Duplicate Behavior | Verdict |
| :--- | :--- | :--- |
| **Unique per-upload storage paths** (`<field_id>/<uuid4().hex>.<ext>`) | Upload A writes `<field_id_A>/<uuid_A>.pdf` and commits. Upload B writes `<field_id_B>/<uuid_B>.pdf`, hits `IntegrityError`, rolls back, and deletes **only** `<field_id_B>/<uuid_B>.pdf`. Upload A's committed file is untouched. | **RECOMMENDED.** Zero cross-request deletion risk. |
| **Content-addressed storage** (`<sha256>.<ext>`) | Upload A and Upload B both write to `<sha256>.pdf`. When Upload B hits `IntegrityError` and runs cleanup `delete_evidence(rel_path)`, **Upload B deletes Upload A's committed evidence file.** | **REJECTED.** Unsafe without distributed locks or reference counting. |

### Safe Cleanup Ownership Rule
- Cleanup (`storage.delete_evidence(rel_path)`) may **only** delete the request-scoped `rel_path` generated in the current request's stack frame (`uuid4().hex`), and **only** after `db.rollback()` has confirmed the current request did not commit that path.

---

## 2. Database & Filesystem Consistency Failure Matrix

| Stage | Failure Mode | Result & Recovery |
| :--- | :--- | :--- |
| **1. Temp file creation** (`EVIDENCE_DIR/<field_id>/.tmp_<uuid>.<ext>`) | Disk full / permission error | Exception before `os.replace()` and before `db.commit()`. DB untouched; `try/finally` in `save_evidence()` unlinks `.tmp_*` (`missing_ok=True`). |
| **2. File validation** (`validate_evidence_bytes`) | Invalid signature, oversized, decompression bomb | Runs in memory before disk write or DB write. Returns `422`/`413` with zero side effects. |
| **3. Atomic file replacement** (`os.replace(tmp, dest)`) | Interrupted / `OSError` | `dest` is never half-written. `try/finally` in `save_evidence()` removes `.tmp_*`. |
| **4. DB transaction & row lock** (`with_for_update`) | Concurrent upload to same `test_id` | **Design correction required (see §4):** Do not hold `FOR UPDATE` across network `await file.read(...)`; acquire `with_for_update()` only after validation, right before `save_evidence()` + `db.commit()`. |
| **5. `db.commit()`** | `IntegrityError` (duplicate SHA-256) or DB error | `db.rollback()` undoes DB row changes; `storage.delete_evidence(rel_path)` removes this request's unique UUID file. Returns `409` on `IntegrityError`. |
| **6. Process interruption (`SIGKILL`)** | Crash between `os.replace()` and `db.commit()` | PostgreSQL rolls back uncommitted transaction. `<uuid>.<ext>` remains on disk unreferenced by any DB row (harmless; not exposed publicly). |
| **7. Cleanup failure** | `delete_evidence(rel_path)` raises `OSError` after `db.rollback()` | DB is already rolled back (no dangling DB ref). Log warning with `rel_path` without masking the `409`/DB error; orphan sweep removes file later. |

### Orphan & Missing-File Detection and Recovery
- **Orphaned files on disk (files without DB records):** Periodic/on-demand reconciliation compares files in `EVIDENCE_DIR` against `SELECT lab_evidence_ref FROM soil_tests WHERE lab_evidence_ref IS NOT NULL`. Only `.tmp_*` files or unreferenced `<uuid>.<ext>` files older than a safe grace window (e.g., 1 hour) are deleted.
- **Database references to missing files:** `GET /soil-tests/{test_id}/evidence/file` catches `FileNotFoundError` and returns `404` ("Evidence file missing on disk."). Integrity audit queries can flag any non-null `SoilTest.lab_evidence_ref` whose target path is missing on disk.

---

## 3. PostgreSQL Design Verification

1. **Partial Unique SHA-256 Index (`uq_soil_tests_evidence_sha256`):**
   - **Appropriate for Phase E7.5.2–E7.5.3:** Enforces global duplicate-file rejection atomically across concurrent workers (`WHERE evidence_sha256 IS NOT NULL`), matching `uq_soil_images_sha256`.
   - **Future E7.5.3+ Consideration:** If rejected evidence (`EVIDENCE_REJECTED`) is later allowed to be replaced by a new upload, or if a single multi-page lab PDF legitimately covers multiple `SoilTest`s, this index scope can be adjusted in a future migration without blocking E7.5.2.1.
2. **`SoilTest` Columns vs Separate Evidence Table:**
   - Keeping the 5 additive columns on `SoilTest` is **appropriate now** because `SoilTest` already holds `lab_report_id`, `lab_evidence_ref`, `laboratory_name`, `evidence_review_status`, `evidence_reviewer_id`, `evidence_review_date`, and `rejection_reason`.
   - **Limitation:** Supports at most **1 evidence document per `SoilTest`**. If multiple evidence documents per `SoilTest` (1:N) or multi-round review history are needed later, introduce a `soil_test_evidence` child table in a subsequent additive migration.
3. **Reviewer Metadata:**
   - Already present on `SoilTest` (`evidence_reviewer_id`, `evidence_review_date`, `rejection_reason`), keeping the entire evidence lifecycle cohesive.
4. **Readability of Existing Evidence References:**
   - All 5 new columns are nullable, existing `lab_evidence_ref` values remain readable, and read-only fallback to `.evidence_registry.json` preserves metadata for any pre-migration local files.

---

## 4. Remaining Critical Risks & Required Design Corrections

1. **Correction 1 — Move `with_for_update()` After Network Read & Validation:**
   - **Risk in E7.5.2.1 Draft:** Step 1 of §4 acquired `SELECT ... FOR UPDATE` before `await file.read(...)`. Holding a PostgreSQL row lock during slow client uploads creates lock contention / slow-loris DoS risk.
   - **Required Fix:** Perform auth, initial non-locking `obj.lab_evidence_ref` check, `await file.read(max_bytes + 1)`, `validate_evidence_bytes()`, and fast-path SHA-256 check **first**; then begin the short DB lock (`with_for_update()` on non-SQLite dialects), re-check `obj.lab_evidence_ref is None`, call `save_evidence()`, update `obj`, and `db.commit()`.
2. **Correction 2 — `save_evidence()` Must Clean Up `.tmp_*` on `os.replace()` Failure:**
   - **Required Fix:** Wrap temp-file write + `os.fsync()` + `os.replace()` in `try ... except:` that unlinks `tmp_path` (`missing_ok=True`) before re-raising.
3. **Correction 3 — `delete_evidence()` Failure Must Not Mask `409` or DB Rollback:**
   - **Required Fix:** In `storage.delete_evidence()`, catch `OSError` and log a warning (already silent `pass` in `storage.py`; adding `logger.warning` improves observability without breaking `409` responses).

---

## 5. Migration & Rollback Verification

- **Additive:** Adds only 5 nullable columns (`evidence_sha256`, `evidence_content_type`, `evidence_size_bytes`, `evidence_submitted_by_farmer_id`, `evidence_submitted_at`) and 2 indexes (`ix_soil_tests_evidence_sha256`, `uq_soil_tests_evidence_sha256`) on `soil_tests`.
- **Preserves Existing Data:** All existing PostgreSQL records (`139` rows across 6 tables, including `31` `soil_tests` rows), `verification_status` values, and any existing evidence references remain untouched.
- **Safe Rollback:** Dedicated rollback script drops only `uq_soil_tests_evidence_sha256`, `ix_soil_tests_evidence_sha256`, and the 5 additive columns, restoring the exact E7.4 schema.

---

## 6. Final Implementation Sequence

1. **Models & Migration/Rollback Scripts:** Add the 5 nullable columns + partial unique index to `app/models.py`; create idempotent `scripts/migrate_add_evidence_metadata_columns.py` and `scripts/rollback_evidence_metadata_columns.py`.
2. **Atomic Storage (`app/services/storage.py`):** Update `save_evidence()` to write `<field_id>/.tmp_<uuid>.<ext>` -> `fsync` -> `os.replace()` with `tmp_path` cleanup on error; keep `.evidence_registry.json` read-only for legacy fallback and remove mutable registry writes.
3. **Router Upload Transaction (`app/routers/soil_tests.py`):** Implement the corrected upload sequence (read & validate before `with_for_update()`, atomic `save_evidence()`, single `db.commit()`, `IntegrityError` -> `db.rollback()` + `delete_evidence(rel_path)` -> `409`, plus `X-Content-Type-Options: nosniff` and `Content-Disposition: attachment` on download).
4. **Tests (`tests/test_lab_evidence_upload.py`):** Implement all 7 test groups from E7.5.2.1 §9 (including concurrent uploads, concurrent duplicate SHA-256 asserting the winner's file remains intact on disk, DB failure rollback, `os.replace` failure cleanup, missing file/metadata, compatibility, and status tampering).
5. **Controlled PostgreSQL Migration:** After implementation & test verification, take a `pg_dump` backup, run `migrate_add_evidence_metadata_columns.py`, and verify `soildb` row counts and indexes.

---

## 7. Explicit Approval Recommendation

**APPROVED FOR IMPLEMENTATION (Phase E7.5.2.1 Implementation)** — provided the 3 design corrections in §4 (deferred `with_for_update()`, `.tmp_*` cleanup in `save_evidence()`, and non-masking `delete_evidence()` logging) are applied directly during implementation.

