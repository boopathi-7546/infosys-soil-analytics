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

