# Phase E7.5.2.1 – Evidence Storage Reliability Remediation Design

**Status:** Design Only (Read-Only Assessment — No Code, Database, or Registry Changes Made)  
**Target:** Remediate critical concurrency, atomicity, and DB/filesystem consistency issues identified in `PHASE_E7_5_2_SECURITY_AND_STORAGE_REVIEW.md` prior to implementing Phase E7.5.3 (Reviewer Approval Workflow).

---

## 1. Current Architecture Assessment

### 1.1 Components Inspected
- **Validation (`app/services/evidence_validation.py`):** Validates `%PDF-` + `%%EOF`, Pillow `verify()`/`load()` for JPEG/PNG, `Image.MAX_IMAGE_PIXELS` decompression-bomb limit, `MAX_EVIDENCE_MB` size limit, and computes raw-byte SHA-256. **No reliability defects.**
- **Storage & Registry (`app/services/storage.py`):**
  - `save_evidence()` writes directly via `dest.write_bytes(data)` (non-atomic).
  - `.evidence_registry.json` is read and written via `_load_evidence_registry()` and `register_evidence_metadata()` using `reg_path.write_text(...)` with no locking and no atomic replacement.
  - `_load_evidence_registry()` catches `(OSError, json.JSONDecodeError)` and silently returns `{"by_sha256": {}, "by_ref": {}}`, causing subsequent uploads to wipe all prior registry entries on corruption.
- **API Router (`app/routers/soil_tests.py`):**
  - `POST /soil-tests/{test_id}/evidence` checks `obj.lab_evidence_ref`, calls `find_evidence_by_sha256(ev.sha256)`, calls `save_evidence()`, executes `db.commit()`, and then calls `register_evidence_metadata()`.
  - Because `db.commit()` occurs **before** `register_evidence_metadata()`, the `except Exception:` handler's `db.rollback()` is a no-op while `storage.delete_evidence(rel_path)` deletes the file—leaving PostgreSQL with a committed `lab_evidence_ref` pointing to a deleted file.
- **Models, Database, & Migrations (`app/models.py`, `app/database.py`, `scripts/migrate_add_sample_identity_and_evidence.py`):**
  - `SoilTest` already contains `lab_report_id`, `lab_evidence_ref`, `laboratory_name`, `evidence_review_status`, `evidence_reviewer_id`, `evidence_review_date`, and `rejection_reason`.
  - The repository already uses PostgreSQL + SQLite-compatible idempotent additive migrations and partial unique indexes (e.g., `uq_soil_images_sha256` on `soil_images.image_sha256`).

---

## 2. Option A vs Option B Comparison

| Dimension | Option A: Harden JSON Registry | Option B: PostgreSQL-Backed Evidence Metadata |
| :--- | :--- | :--- |
| **Concurrency & Race Safety** | Requires cross-platform OS file locking (`msvcrt` on Windows + `fcntl` on Linux) around the entire check-write-commit-register window; fragile across network/container filesystems and multi-worker deployments. | **Native ACID concurrency.** PostgreSQL row locks (`SELECT ... FOR UPDATE`) and partial unique index `uq_soil_tests_evidence_sha256` prevent concurrent duplicate SHA-256 uploads and concurrent overwrites atomically across all workers. |
| **Atomicity & Crash Recovery** | Requires temp-file + `os.replace()` for both binary and JSON, plus backup `.bak` recovery on JSON corruption; still suffers from **two-phase commit / split-brain** between PostgreSQL and `.evidence_registry.json`. | **Single transactional commit.** Metadata + SHA-256 uniqueness commit atomically inside PostgreSQL. Binary write happens before `db.commit()` using temp-file + `os.replace()`, so DB rollback + file unlink cleanly recover from any failure. |
| **Security & Integrity** | Metadata lives in an unindexed JSON file outside DB constraints; corruption or accidental deletion disables duplicate detection. | Enforced by PostgreSQL schema constraints, foreign keys (`farmers.id`), and transactional isolation. |
| **Complexity** | High operational complexity (cross-platform locking, JSON backup rotation, two-system reconciliation). | **Low operational complexity.** Reuses the exact `uq_soil_images_sha256` partial-unique-index pattern already established in Phase E7.3. |
| **Phase E7.5.3 Readiness** | Reviewer endpoints still need to coordinate with `.evidence_registry.json` when reading/updating evidence state. | All evidence state (`evidence_sha256`, `content_type`, `size_bytes`, `submitted_by`, `submitted_at`, `evidence_review_status`) lives together on `SoilTest`. |
| **Migration Risk** | Zero DB migration, but high ongoing production reliability risk. | **Very low migration risk:** 5 nullable columns + 2 additive indexes on `soil_tests` (31 existing rows untouched, fully reversible). |

---

## 3. Recommended Architecture and Justification

**Recommendation: Option B — PostgreSQL-Backed Evidence Metadata + Private Atomic Filesystem Storage.**

**Justification:**
1. **Eliminates Split-Brain:** Removing `.evidence_registry.json` as the source of truth eliminates DB-to-JSON divergence and silent JSON wipe vulnerabilities.
2. **Database-Enforced Uniqueness:** A partial unique index (`uq_soil_tests_evidence_sha256`) guarantees at most one `SoilTest` can register a given SHA-256 even under simultaneous multi-worker requests.
3. **Clean Transaction Boundary:** Writing the validated binary atomically to private disk *before* `db.commit()` makes `db.commit()` the single atomic commit point. Any failure before or during `db.commit()` cleanly triggers `db.rollback()` and deletes the unreferenced file.
4. **Cross-Platform Simplicity:** Avoids Windows (`msvcrt`) vs POSIX (`fcntl`) file-locking edge cases.

---

## 4. Upload Transaction Workflow (Option B)

Target flow for `POST /api/soil-tests/{test_id}/evidence`:

1. **Authenticate & Lock `SoilTest` Row:**
   - Verify JWT (`get_current_farmer`) and field ownership (`_get_farmer_soil_test_or_404`).
   - On PostgreSQL (non-SQLite dialects), acquire a row lock (`SELECT ... FOR UPDATE` via `.with_for_update()`) on `SoilTest` so concurrent uploads to the same `test_id` serialize cleanly.
   - If `obj.lab_evidence_ref` is already set -> return `409 Conflict`.
2. **Validate Form Inputs & `SoilSample` Linkage:**
   - Strip and validate `lab_report_id` and `laboratory_name` (`422` if blank).
   - If `soil_sample_id` is provided, verify `SoilSample` belongs to `obj.field_id` (`404` otherwise) and does not conflict with an existing `obj.soil_sample_id` (`409` otherwise).
3. **Bounded Read & Content Validation:**
   - Read at most `max_bytes + 1` from `UploadFile`; return `413` if exceeded.
   - Run `validate_evidence_bytes(raw)` (`422` on invalid PDF/JPEG/PNG, decompression bomb, or empty file).
4. **Fast-Path Duplicate Check:**
   - Query `SoilTest` for `evidence_sha256 == ev.sha256`. If found -> return `409 Conflict` before touching disk.
5. **Atomic Private File Write:**
   - `storage.save_evidence(obj.field_id, ev.ext, ev.data)` writes to `EVIDENCE_DIR/<field_id>/.tmp_<uuid>.<ext>`, flushes (`os.fsync` where supported), and atomically renames via `os.replace()` to `EVIDENCE_DIR/<field_id>/<uuid>.<ext>`.
6. **Transactional DB Update (Single Commit Point):**
   - Set on `obj`:
     - `lab_report_id`, `laboratory_name`, `lab_evidence_ref = rel_path`
     - `evidence_review_status = "PENDING_EVIDENCE_REVIEW"`
     - `verification_status = "user_entered_unverified"` (if `None` or `"laboratory_verified"`)
     - `evidence_sha256 = ev.sha256`
     - `evidence_content_type = ev.content_type`
     - `evidence_size_bytes = ev.size_bytes`
     - `evidence_submitted_by_farmer_id = current_farmer.id`
     - `evidence_submitted_at = datetime.now(timezone.utc)`
   - Execute `db.commit()`:
     - **On `IntegrityError`** (e.g., concurrent duplicate SHA-256 hitting `uq_soil_tests_evidence_sha256`): `db.rollback()`, `storage.delete_evidence(rel_path)`, return `409 Conflict`.
     - **On any other `Exception`**: `db.rollback()`, `storage.delete_evidence(rel_path)`, re-raise.
7. **Return `EvidenceMetadataOut`** (`201 Created`) with `X-Content-Type-Options: nosniff` on download responses (`GET /evidence/file` also sets `Content-Disposition: attachment`).

### How Every Failure Mode Is Prevented
- **DB ref to missing file:** File is written and `os.replace()`-committed on disk *before* `db.commit()`.
- **File without DB record:** Any pre-commit or commit-time failure deletes `rel_path` in the `except` block.
- **Concurrent duplicate SHA-256:** Enforced atomically by `uq_soil_tests_evidence_sha256` (`IntegrityError` -> rollback + delete temp/new file + `409`).
- **Partial uploads after process crash:** Atomic temp-file + `os.replace()` guarantees no partial/truncated file ever appears at `<uuid>.<ext>`.

---

## 5. Recovery and Cleanup Strategy

1. **Process Crash Before `db.commit()`:**
   - PostgreSQL automatically rolls back the uncommitted transaction; `SoilTest.lab_evidence_ref` remains `NULL`.
   - Any leftover `.tmp_*` or unreferenced `<uuid>.<ext>` file is inert (no DB row points to it and no static mount exposes it).
2. **Orphaned File Sweep (Optional Maintenance Utility):**
   - A read-only audit / dry-run-first cleanup script can compare files under `EVIDENCE_DIR` against `SELECT lab_evidence_ref FROM soil_tests WHERE lab_evidence_ref IS NOT NULL`:
     - Delete `.tmp_*` files older than e.g. 1 hour.
     - Report (and optionally quarantine/delete) unreferenced files not present in `soil_tests.lab_evidence_ref`.
3. **Missing File on Disk (External Deletion):**
   - `GET /soil-tests/{test_id}/evidence` still returns DB metadata.
   - `GET /soil-tests/{test_id}/evidence/file` catches `FileNotFoundError` and returns `404` ("Evidence file missing on disk.").

---

## 6. Database Schema & Migration Requirements

### 6.1 Additive Columns on `soil_tests`
All columns are **nullable** so existing rows require no backfill and remain 100% compatible:

| Column | PostgreSQL Type | SQLite Type | Purpose |
| :--- | :--- | :--- | :--- |
| `evidence_sha256` | `VARCHAR(64)` | `VARCHAR(64)` | SHA-256 digest of uploaded evidence bytes |
| `evidence_content_type` | `VARCHAR(64)` | `VARCHAR(64)` | Validated MIME type (`application/pdf`, `image/jpeg`, `image/png`) |
| `evidence_size_bytes` | `INTEGER` | `INTEGER` | Validated file size in bytes |
| `evidence_submitted_by_farmer_id` | `INTEGER REFERENCES farmers(id) ON DELETE SET NULL` | `INTEGER REFERENCES farmers(id) ON DELETE SET NULL` | Authenticated uploader ID |
| `evidence_submitted_at` | `TIMESTAMP WITH TIME ZONE` | `DATETIME` | UTC upload timestamp |

### 6.2 Indexes
- `ix_soil_tests_evidence_sha256`: non-unique index on `soil_tests (evidence_sha256)`.
- `uq_soil_tests_evidence_sha256`: partial unique index on `soil_tests (evidence_sha256) WHERE evidence_sha256 IS NOT NULL` (only created after verifying zero non-null duplicates exist).

### 6.3 Migration & Rollback Scripts
- Follow the exact pattern of `scripts/migrate_add_sample_identity_and_evidence.py` and `scripts/rollback_sample_identity_and_evidence.py`:
  - Idempotent column/index checks via SQLAlchemy `inspect(engine)`.
  - Explicit execution only (never auto-run on FastAPI startup).
  - Matching rollback script dropping `uq_soil_tests_evidence_sha256`, `ix_soil_tests_evidence_sha256`, and the 5 additive columns without touching pre-existing data.

---

## 7. Canonical Evidence Statuses & Alias Strategy

- **Canonical Values:**
  - `PENDING_EVIDENCE_REVIEW`
  - `EVIDENCE_APPROVED`
  - `EVIDENCE_REJECTED`
- **Legacy Alias Normalization (Read/Import Boundary Only):**
  - `APPROVED` -> `EVIDENCE_APPROVED`
  - `REJECTED` -> `EVIDENCE_REJECTED`
  - Normalized via a single helper function when ingesting legacy Phase E5 CSVs/records; API responses and database writes **always** use the canonical `EVIDENCE_*` constants.
- **Reviewer-Only Control:**
  - Ordinary farmer upload/update endpoints hardcode `evidence_review_status = "PENDING_EVIDENCE_REVIEW"` on upload and ignore/reject any client-supplied `evidence_review_status`, `evidence_reviewer_id`, `evidence_review_date`, `rejection_reason`, or `verification_status="laboratory_verified"`.

---

## 8. Backward Compatibility

- **Existing PostgreSQL Data:** All 31 existing `soil_tests` rows (with `lab_evidence_ref = NULL`) remain untouched.
- **Pre-Migration `.evidence_registry.json` Fallback:** During read endpoints (`GET /evidence`, `GET /evidence/file`), if `obj.evidence_sha256` / `obj.evidence_content_type` are `NULL` on a legacy record, perform a read-only fallback lookup in `.evidence_registry.json` (if present), defaulting `media_type` to `application/octet-stream` if absent. New uploads no longer write to `.evidence_registry.json`.

---

## 9. Test Plan

Expand `tests/test_lab_evidence_upload.py` to cover:
1. **Concurrent Uploads (Distinct Files):** Two concurrent threads uploading different PDFs succeed (`201`) and both records persist with distinct `lab_evidence_ref` and `evidence_sha256` values.
2. **Concurrent Duplicate SHA-256 Uploads:** Two concurrent threads uploading the identical PDF to two `SoilTest`s — exactly one succeeds (`201`) and the other receives `409 Conflict`, with only one file retained on disk.
3. **Database Transaction Failure / `IntegrityError` Rollback:** Mock `db.commit()` to raise `IntegrityError` or `RuntimeError` -> verify `db.rollback()` leaves `lab_evidence_ref` as `None` and `storage.save_evidence()`'s file is deleted from disk.
4. **File-Write Interruption:** Mock `os.replace` to fail during `save_evidence()` -> verify no partial `.pdf` file exists at the destination and `SoilTest` remains unmodified.
5. **Missing File & Missing Metadata:**
   - File deleted on disk while DB row exists -> `GET /evidence` returns `200` (DB metadata) and `GET /evidence/file` returns `404`.
   - Legacy DB row with `evidence_sha256 = None` and no `.evidence_registry.json` -> `GET /evidence` returns `200` and `GET /evidence/file` streams with `application/octet-stream`.
6. **Existing Evidence Compatibility:** Existing `SoilTest` rows without evidence remain unaffected; legacy `.evidence_registry.json` read fallback works when DB metadata columns are `NULL`.
7. **Authorization & Status-Tampering:**
   - Cross-farmer `POST`, `GET /evidence`, `GET /evidence/file`, and cross-farmer `soil_sample_id` all return `404`; unauthenticated returns `401`.
   - Supplying extra form fields `evidence_review_status=EVIDENCE_APPROVED` or `verification_status=laboratory_verified` on upload leaves `evidence_review_status="PENDING_EVIDENCE_REVIEW"` and `verification_status="user_entered_unverified"`.
   - Security headers (`X-Content-Type-Options: nosniff`, `Content-Disposition: attachment`) verified on `GET /evidence/file`.

---

## 10. Implementation Sequence & Rollback Plan

### Implementation Sequence
1. **Models & Migration Scripts:** Update `app/models.py` (`SoilTest` + partial unique index metadata) and create idempotent `scripts/migrate_add_evidence_metadata_columns.py` + `scripts/rollback_evidence_metadata_columns.py`.
2. **Atomic Storage (`app/services/storage.py`):** Update `save_evidence()` to use temp-file + `os.replace()`; keep read-only legacy registry lookup helper for backward compatibility and remove mutable JSON registry writes.
3. **Router Transaction & Security Hardening (`app/routers/soil_tests.py`):** Implement Option B upload flow with `with_for_update()` (PostgreSQL), `IntegrityError` handling, single `db.commit()` point, cleanup on failure, and `nosniff` / `Content-Disposition` headers on download.
4. **Tests (`tests/test_lab_evidence_upload.py`):** Implement all 7 test groups above and run full `pytest` suite.
5. **Controlled PostgreSQL Migration (after review approval):** Take `pg_dump` backup, run migration script, verify row counts and partial unique index on `soildb`.

### Rollback Plan
1. **Application Rollback:** Revert changes to `app/models.py`, `app/services/storage.py`, and `app/routers/soil_tests.py`.
2. **Database Rollback:** Run `scripts/rollback_evidence_metadata_columns.py` to drop `uq_soil_tests_evidence_sha256`, `ix_soil_tests_evidence_sha256`, and the 5 nullable `evidence_*` columns, restoring the exact E7.4 PostgreSQL schema with zero loss to pre-existing data.

