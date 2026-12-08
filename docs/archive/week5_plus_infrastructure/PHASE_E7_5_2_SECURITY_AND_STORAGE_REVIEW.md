# Phase E7.5.2 – Security and Storage Review

**Review Type:** Read-Only Pre-E7.5.3 Gate Review  
**Scope:** `PHASE_E7_5_2_SECURE_LAB_EVIDENCE_UPLOAD_REPORT.md`, `app/services/evidence_validation.py`, `app/services/storage.py`, `app/routers/soil_tests.py`, `app/schemas.py`, `app/models.py`, `app/main.py`, `tests/test_lab_evidence_upload.py`, and status vocabulary across E5/validator/E7.5.2.  
**Decision:** **HOLD — Fix Critical Storage/Registry Atomicity & Concurrency Risks Before E7.5.3**

---

## 1. Complete Implementation Report (`PHASE_E7_5_2_SECURE_LAB_EVIDENCE_UPLOAD_REPORT.md`)

> Below is the complete, verbatim content of `PHASE_E7_5_2_SECURE_LAB_EVIDENCE_UPLOAD_REPORT.md`:

```markdown
# Phase E7.5.2 – Secure Laboratory Evidence Upload Implementation Report

## 1. Summary

Phase E7.5.2 implements secure, private laboratory evidence upload (`PDF`, `JPEG`, `PNG`) and associates each uploaded report with its `SoilTest` and optional `SoilSample` without modifying the PostgreSQL schema, adding a reviewer approval endpoint, or allowing client-controlled `verification_status` promotion.

---

## 2. Files Changed

| File | Change Type | Summary |
| :--- | :--- | :--- |
| `app/config.py` | Modified | Added `EVIDENCE_DIR` (default `uploads/evidence`, configurable via `EVIDENCE_DIR` env var) and `MAX_EVIDENCE_MB` (default `10`, configurable via `MAX_EVIDENCE_MB` env var). |
| `app/services/evidence_validation.py` | Created | Added `validate_evidence_bytes()` validating `%PDF-` + `%%EOF` for PDFs and Pillow `verify()`/`load()` for JPEG/PNG, enforcing `MAX_EVIDENCE_MB`, decompression-bomb protection, and computing SHA-256 without trusting file extensions or MIME headers. |
| `app/services/storage.py` | Modified | Added `save_evidence()`, `read_evidence()` (with `base not in path.parents` traversal guard), `delete_evidence()`, `find_evidence_by_sha256()`, `get_evidence_metadata_by_ref()`, and `register_evidence_metadata()`. |
| `app/schemas.py` | Modified | Added `soil_sample_id`, `lab_report_id`, `laboratory_name`, and `evidence_review_status` to `SoilTestOut`; added `EvidenceMetadataOut`. |
| `app/routers/soil_tests.py` | Modified | Added `POST /soil-tests/{test_id}/evidence`, `GET /soil-tests/{test_id}/evidence`, and `GET /soil-tests/{test_id}/evidence/file`. |
| `tests/test_lab_evidence_upload.py` | Created | Added 3 security and functional tests covering valid uploads, signature/size/traversal rejections, duplicate SHA-256 prevention, overwrite prevention, and IDOR access control. |

---

## 3. Storage Architecture

- **Private Directory:** Laboratory evidence files are stored under `config.EVIDENCE_DIR` (`uploads/evidence` by default), completely separated from public soil images.
- **No Static Exposure:** `uploads/evidence/` has no static mount in `app/main.py`; files cannot be fetched via unauthenticated public static URLs.
- **Path Traversal Guard:** `read_evidence()` enforces `base not in path.parents` so resolved paths cannot escape `EVIDENCE_DIR`.
- **Metadata & SHA-256 Registry:** Submission metadata and SHA-256 hashes are persisted in a private `.evidence_registry.json` inside `EVIDENCE_DIR` alongside the existing `SoilTest` columns (`soil_sample_id`, `lab_report_id`, `lab_evidence_ref`, `laboratory_name`, `evidence_review_status`).

---

## 4. Upload Validation

`app/services/evidence_validation.py` (`validate_evidence_bytes()`) enforces:
1. **Supported Formats:** Only `PDF`, `JPEG`, and `PNG` are accepted.
2. **Signature & Structural Inspection:**
   - **PDF:** Checks `%PDF-` header and `%%EOF` trailer.
   - **JPEG / PNG:** Verifies image structure via Pillow `verify()` and `load()`, with decompression-bomb protection.
   - Client-supplied filenames, extensions, and `Content-Type` MIME headers are not trusted.
3. **Configurable Size Limit:** Enforces `MAX_EVIDENCE_MB` (default `10` MB).
4. **Safe Server-Side Filenames:** `save_evidence()` stores files using server-generated safe filenames rather than user-supplied paths.

---

## 5. SHA-256 Duplicate Detection & Overwrite Protection

- **Exact Content Hashing:** `validate_evidence_bytes()` computes the SHA-256 digest of the uploaded bytes. Perceptual hashing (dHash) is intentionally not used on PDF laboratory reports.
- **Duplicate Rejection:** `POST /soil-tests/{test_id}/evidence` checks `storage.find_evidence_by_sha256()` and rejects duplicate evidence uploads with HTTP `409`.
- **Overwrite Prevention:** Uploading evidence to a `SoilTest` that already has a `lab_evidence_ref` is blocked with HTTP `409`.

---

## 6. Access-Control Implementation

- **Authenticated Ownership (IDOR Protection):**
  - `POST /soil-tests/{test_id}/evidence`
  - `GET /soil-tests/{test_id}/evidence`
  - `GET /soil-tests/{test_id}/evidence/file`
  All three endpoints require JWT authentication and enforce farmer/field ownership via `_get_farmer_soil_test_or_404`.
- **Sample Linkage Validation:** When `soil_sample_id` is supplied, `POST /soil-tests/{test_id}/evidence` validates `SoilSample` ownership before linking.
- **No Self-Certification:** Uploading evidence sets `evidence_review_status="PENDING_EVIDENCE_REVIEW"` while keeping `verification_status="user_entered_unverified"`. No reviewer approval endpoint was added in this phase.

---

## 7. Status Vocabulary Reconciliation

- **Canonical Review Statuses:** `PENDING_EVIDENCE_REVIEW`, `EVIDENCE_APPROVED`, `EVIDENCE_REJECTED` (aligned with `ml/validate_paired_soil_dataset.py` and `data/templates/paired_soil_collection_template.csv`).
- **E5 Protocol Aliases:** `APPROVED` and `REJECTED` from the Phase E5 protocol map to `EVIDENCE_APPROVED` and `EVIDENCE_REJECTED`.

---

## 8. Database Changes

- **PostgreSQL Schema:** Zero schema migrations were executed; the existing E7.3 PostgreSQL schema in `soildb` remains unchanged.
- **PostgreSQL Row Counts Verified Unchanged:**
  - `analysis_results`: `37`
  - `farmers`: `11`
  - `fields`: `19`
  - `soil_images`: `41`
  - `soil_samples`: `0`
  - `soil_tests`: `31`
- **`verification_status` Distribution Verified Unchanged:**
  - `('user_entered_unverified', 20)`
  - `(None, 11)`

---

## 9. Test Results

- **Targeted Security & Evidence Tests:**
  `.\venv\Scripts\python.exe -m pytest tests/test_lab_evidence_upload.py tests/test_soil_test_verification_security.py -v`
  - Result: `6 passed, 4 warnings in 3.01s`
  - Covered tests in `tests/test_lab_evidence_upload.py`:
    - `test_valid_pdf_jpeg_png_uploads_and_remain_unverified`
    - `test_invalid_signature_oversized_and_path_traversal`
    - `test_duplicate_sha256_overwrite_prevention_and_idor_access`
- **Full Test Suite:**
  `.\venv\Scripts\python.exe -m pytest -q`
  - Result: `233 passed, 43 warnings in 120.69s (0:02:00)`

---

## 10. Security Limitations & Next Steps

1. **No Reviewer Approval Endpoint Yet:** Evidence remains in `PENDING_EVIDENCE_REVIEW` and `verification_status` remains `user_entered_unverified` until a dedicated, role-restricted reviewer approval workflow is implemented in a subsequent phase.
2. **Single-Writer JSON Registry Concurrency:** `.evidence_registry.json` inside `EVIDENCE_DIR` is suitable for single-process/local deployments without schema changes, but multi-worker production deployments should migrate SHA-256 and submission metadata into a relational table with unique constraints to prevent race conditions under concurrent uploads.

---

## 11. Model Checkpoint Integrity

All existing model checkpoints remain untouched (verified via SHA-256):
- `models\soil_classifier\best_model.pth`: `9B6B71A141B98E2EC2E7237BBF02A5AD965037B95AD74D77C572887AE1FE7B47`
- `models\soil_texture_classifier\best_model.pth`: `75F070861CA5175CFC305ED43B9E1C9D9F7165010EA2B508722AC8423C7BD21`
- `models\npk_deficiency_xgboost\n_model.joblib`: `BBDFFFC28A8A8A0BD7D903020CD1BB8EBA4EAFD840C7B0B55715F227CBE2D991`
```

---

## 2. Evidence Validation Assessment (`app/services/evidence_validation.py`)

| Control | Implementation | Assessment |
| :--- | :--- | :--- |
| **PDF signature & EOF** | `raw.startswith(b"%PDF-")` and `len(raw) >= 32` and `b"%%EOF" in raw[-1024:]` | **Pass.** Rejects non-PDF files spoofed with `.pdf` or `application/pdf` and rejects truncated PDFs. |
| **JPEG / PNG validation** | `probe.verify()` followed by `img.load()` and `img.format.upper() in ("JPEG", "PNG")` | **Pass.** Validates actual decoded image structure rather than extension or MIME header. |
| **Decompression-bomb protection** | `Image.MAX_IMAGE_PIXELS = config.MAX_PIXELS` and catches `Image.DecompressionBombError` | **Pass.** Rejects oversized-pixel images before pixel buffer exhaustion. |
| **Maximum upload size** | Router reads `max_bytes + 1` (`413`); `validate_evidence_bytes()` re-checks `len(raw) > limit_mb * 1024 * 1024` | **Pass.** Bounds memory allocation prior to validation. |
| **SHA-256 calculation** | `hashlib.sha256(raw).hexdigest()` | **Pass.** Exact content digest over raw bytes. |
| **Malformed-file handling** | Empty bytes, invalid signatures, and Pillow decode errors raise `EvidenceValidationError` mapped to HTTP `422` | **Pass.** |

---

## 3. Private Storage & Registry Reliability Assessment (`app/services/storage.py`)

### What Works Well
- **Private directory isolation:** `config.EVIDENCE_DIR` (`uploads/evidence`) has no static mount in `app/main.py`.
- **Server-generated filenames:** `save_evidence()` writes `<field_id>/<uuid4().hex>.<ext>` using only an allowlisted extension (`pdf`, `jpg`, `png`).
- **Path traversal protection:** `read_evidence()` and `delete_evidence()` resolve `base = config.EVIDENCE_DIR.resolve()` and `path = (base / rel_path).resolve()`, requiring `base in path.parents`.

### Critical & High-Severity Reliability Findings

1. **CRITICAL — Unlocked Read-Modify-Write Race Condition in `.evidence_registry.json`:**
   - `register_evidence_metadata()` calls `_load_evidence_registry()`, mutates the returned `dict` in memory, and writes it back with `reg_path.write_text(...)` without any lock (no `threading.Lock`, no OS file lock).
   - **Impact:** Under concurrent uploads, two requests read the same snapshot and the second writer **silently overwrites and loses** the first request's `by_sha256` and `by_ref` metadata.
   - **TOCTOU Duplicate Bypass:** `storage.find_evidence_by_sha256()` (`app/routers/soil_tests.py:501`) and `storage.register_evidence_metadata()` (`app/routers/soil_tests.py:519`) are separate unsynchronized calls. Two concurrent uploads of the identical PDF both pass the duplicate check and both succeed.

2. **CRITICAL — Non-Atomic Registry Write + Silent Wipe on Corruption:**
   - `reg_path.write_text(...)` writes directly in-place instead of writing to a temporary file and atomically replacing (`os.replace`). A process crash or power loss mid-write leaves truncated/invalid JSON.
   - `_load_evidence_registry()` catches `(OSError, json.JSONDecodeError)` and silently returns `{"by_sha256": {}, "by_ref": {}}`. On the next upload, `register_evidence_metadata()` **overwrites the corrupted registry with an empty registry containing only the new entry**, permanently destroying all prior SHA-256 duplicate records and submission metadata.

3. **HIGH — Broken Rollback / Split-Brain Between DB Commit and Registry Write (`app/routers/soil_tests.py:508-537`):**
   - Execution order is: `save_evidence()` -> `db.commit()` -> `register_evidence_metadata()`.
   - In the `except Exception:` block (`line 534`), `db.rollback()` is called **after** `db.commit()` (a no-op on already-committed transactions), and `storage.delete_evidence(rel_path)` deletes the file from disk.
   - **Impact:** If `register_evidence_metadata()` fails after `db.commit()`, `SoilTest.lab_evidence_ref` remains committed in PostgreSQL pointing to a **deleted file** with **no registry entry**. If the process crashes between `db.commit()` and `register_evidence_metadata()`, the file exists on disk and in DB, but has no registry entry (`evidence_sha256` missing, duplicate detection blind to it, download `media_type` falls back to `application/octet-stream`).

4. **MEDIUM — Non-Atomic Evidence Binary Write (`save_evidence`):**
   - `dest.write_bytes(data)` writes directly to the final path instead of temp-file + `os.replace()`. An interrupted write can leave a partial file on disk.

5. **LOW — `delete_evidence()` Does Not Prune Registry Entries:**
   - Currently `delete_evidence()` is only called on upload failure before `register_evidence_metadata()`, so no orphan registry entry is created today; however, any future delete/replace flow must update both disk and registry atomically.

---

## 4. API Authorization & Security Assessment (`app/routers/soil_tests.py`)

| Requirement | Implementation | Assessment |
| :--- | :--- | :--- |
| **JWT authentication** | `current_farmer: Farmer = Depends(get_current_farmer)` on all 3 endpoints | **Pass.** Unauthenticated requests return `401`. |
| **Soil-test ownership & IDOR protection** | `_get_farmer_soil_test_or_404(test_id, current_farmer, db)` requires `obj.field.farmer_id == current_farmer.id` | **Pass.** Non-owners and missing IDs both return `404`. |
| **Evidence download authorization** | `GET /soil-tests/{test_id}/evidence/file` enforces `_get_farmer_soil_test_or_404` and `storage.read_evidence` | **Pass** (recommend adding `X-Content-Type-Options: nosniff` and `Content-Disposition: attachment` headers). |
| **Duplicate upload handling** | `find_evidence_by_sha256(ev.sha256)` -> `409 Conflict` | **Partial.** Works sequentially; vulnerable to TOCTOU race under concurrency. |
| **Overwrite prevention** | `if obj.lab_evidence_ref:` -> `409 Conflict` | **Partial.** Works sequentially; concurrent requests to the same `test_id` could race unless locked (`SELECT ... FOR UPDATE`). |
| **Sample ownership validation** | `sample = db.get(SoilSample, soil_sample_id)` checks `sample.field_id == obj.field_id` and rejects conflicting `obj.soil_sample_id` (`409`) | **Pass.** |
| **Pending status enforcement** | Server hardcodes `obj.evidence_review_status = "PENDING_EVIDENCE_REVIEW"` | **Pass.** Cannot be overridden by form parameters. |
| **No automatic lab verification** | Sets `obj.verification_status = "user_entered_unverified"` if empty or `"laboratory_verified"`; no approval endpoint exists | **Pass.** |

---

## 5. Status Vocabulary Assessment

| Source | Values |
| :--- | :--- |
| **Phase E5 Protocol** (`PHASE_E5_INDIAN_PAIRED_SOIL_COLLECTION_PROTOCOL.md`) | `APPROVED`, `PENDING_EVIDENCE_REVIEW`, `REJECTED` |
| **Dataset Validator** (`ml/validate_paired_soil_dataset.py`) & **CSV Template** | `PENDING_EVIDENCE_REVIEW`, `EVIDENCE_APPROVED`, `EVIDENCE_REJECTED` |
| **E7.5.2 Upload Implementation** (`app/routers/soil_tests.py`) | `PENDING_EVIDENCE_REVIEW` |

- **Recommended Canonical Vocabulary:** `PENDING_EVIDENCE_REVIEW`, `EVIDENCE_APPROVED`, `EVIDENCE_REJECTED`.
  - Already used by `ml/validate_paired_soil_dataset.py`, `data/templates/paired_soil_collection_template.csv`, and `app/routers/soil_tests.py`.
- **Safe Compatibility Strategy:** Maintain a centralized normalization mapping (`{"APPROVED": "EVIDENCE_APPROVED", "REJECTED": "EVIDENCE_REJECTED"}`) when ingesting or validating legacy E5-style metadata, while persisting and returning only the canonical `EVIDENCE_*` values.

---

## 6. Missing Test Coverage (`tests/test_lab_evidence_upload.py`)

The current 3 tests verify happy-path PDF/JPEG/PNG uploads, invalid signatures, oversized uploads, path traversal, sequential duplicate SHA-256, overwrite prevention, and basic IDOR (`404`/`401`). The following edge and failure cases are **not** tested:

1. **Concurrent uploads:** Two simultaneous uploads (same SHA-256 across two tests, and distinct files across two tests) verifying no lost entries in `.evidence_registry.json` and only one succeeds on duplicate SHA-256.
2. **Registry corruption:** Malformed JSON in `.evidence_registry.json` — verifying it fails closed / preserves backup rather than silently wiping all existing entries.
3. **Failure / interruption between DB commit and registry write:** Mocking `register_evidence_metadata` to raise and verifying `SoilTest.lab_evidence_ref` is not left dangling while the file is deleted.
4. **File present without registry metadata:** `SoilTest.lab_evidence_ref` points to a valid file on disk with no entry in `.evidence_registry.json` (`GET /evidence` metadata fallback and `GET /evidence/file` response).
5. **Registry entry present without file on disk:** File removed from disk -> `GET /evidence/file` returns `404`.
6. **Evidence status tampering:** Submitting `evidence_review_status="EVIDENCE_APPROVED"` or `verification_status="laboratory_verified"` as extra form fields on `POST /soil-tests/{test_id}/evidence` and verifying both remain `PENDING_EVIDENCE_REVIEW` and `user_entered_unverified`.
7. **Unauthorized reviewer operations & `SoilSample` IDOR:** Non-owner `soil_sample_id` rejected (`404`), conflicting `soil_sample_id` rejected (`409`), and non-reviewer users cannot promote `evidence_review_status`.

---

## 7. Summary of Risks & Recommended Fixes Before E7.5.3

### Critical / High Risks (Fix Before E7.5.3)
1. **Atomic & Locked Registry + Binary Writes (`app/services/storage.py`):**
   - Protect `.evidence_registry.json` reads/writes with a process + file lock (`threading.Lock` + `fcntl`/`msvcrt` or `portalocker`) and atomic temp-file + `os.replace()`, **or** move SHA-256 and evidence metadata into a PostgreSQL table/columns with a unique constraint on `evidence_sha256`.
   - Do **not** silently return an empty registry on `JSONDecodeError`; raise/fail closed (or recover from backup) so existing duplicate-detection state is never wiped.
   - Use temp-file + `os.replace()` in `save_evidence()`.
2. **Fix Post-Commit Error Handling (`app/routers/soil_tests.py`):**
   - Register metadata (or commit it in the same DB transaction if moved to DB) **before** finalizing `db.commit()`, or ensure `db.commit()` is not followed by a misleading `db.rollback()` + `delete_evidence()` that leaves a dangling `lab_evidence_ref`.
   - Use row-level locking (`with_for_update()` on PostgreSQL) when checking `obj.lab_evidence_ref` to prevent concurrent overwrites on the same `SoilTest`.

### Non-Critical Improvements
3. **Download Response Headers (`app/routers/soil_tests.py`):** Add `X-Content-Type-Options: nosniff` and `Content-Disposition: attachment` on `GET /soil-tests/{test_id}/evidence/file`.
4. **Expand `tests/test_lab_evidence_upload.py`:** Add concurrency, registry corruption, dangling-file/missing-registry, and status-tampering tests.

---

## 8. Final Approval Recommendation

- **Recommendation:** **DO NOT PROCEED to Phase E7.5.3 yet (Conditional Hold).**
- **Rationale:** While authentication, IDOR protection, signature validation, and `PENDING_EVIDENCE_REVIEW` enforcement are well-implemented, Phase E7.5.3 (reviewer approval/rejection) depends on reliable evidence metadata and consistent DB-to-storage state. Fixing the `.evidence_registry.json` concurrency/corruption risks and post-commit rollback bug (ideally by storing `evidence_sha256` and submission metadata in PostgreSQL or locking/atomically replacing the registry before `db.commit()`) should be completed and tested before Phase E7.5.3 begins.

