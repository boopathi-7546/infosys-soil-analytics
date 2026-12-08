# Phase E7.5.1 — Laboratory Evidence Upload & Reviewer Workflow Audit

**Branch:** `main` (`HEAD b64b2aa` + uncommitted Phases E7.1, E7.3, E7.4)  
**Date:** 2026-12-05  
**Mode:** Strictly read-only audit (no uploads, no DB/model/code/dataset/checkpoint/Git changes).

---

## 1. Current Architecture Summary

- **Database Schema (PostgreSQL `soildb`, post-E7.4):** `SoilSample`, `Farmer.is_reviewer`, `SoilImage.{soil_sample_id, image_sha256, image_dhash}`, and `SoilTest.{soil_sample_id, lab_report_id, lab_evidence_ref, laboratory_name, evidence_review_status, evidence_reviewer_id, evidence_review_date, rejection_reason}` are present in PostgreSQL and `app/models.py`.
- **Self-Certification Fix (E7.1):** `POST /api/fields/{field_id}/soil-tests` blocks `verification_status="laboratory_verified"` with `HTTP 403`.
- **File Storage (`app/services/storage.py`, `app/services/image_validation.py`):** Supports JPEG/PNG soil photos only (`uploads/<field_id>/<uuid>.jpg`) with Pillow decode, decompression-bomb guard, blur check, and authenticated IDOR-protected streaming (no public `/uploads` static mount).

---

## 2. Upload Security Findings

- **PDF / Image Lab Reports:** **NOT SUPPORTED.** `image_validation.py` rejects `application/pdf` (`ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png"}`).
- **Private Evidence Storage & Access:** No dedicated `evidence/` storage helper or authenticated download endpoint (`GET /api/soil-tests/{id}/evidence`) exists.
- **File Hashing & Duplicate Report Detection:** `storage.save_image()` does not compute SHA-256 on uploaded files, and no duplicate-evidence check exists (even though `soil_images.image_sha256` and `uq_soil_images_sha256` now exist in PostgreSQL).
- **Association with `sample_id` & `lab_report_id`:** No API endpoint currently accepts `SoilSample` creation or attaches `lab_evidence_ref` + `lab_report_id` + `laboratory_name` to a `SoilTest`.

---

## 3. Reviewer Authorization Findings

- **Server-Side Flag:** `Farmer.is_reviewer` exists in `app/models.py` and `FarmerOut` (`app/schemas.py`), and `FarmerRegisterIn` prevents self-assignment.
- **Missing Authorization Dependency:** `app/services/auth.py` only defines `get_current_farmer`; **no `get_current_reviewer` dependency** exists yet.
- **Missing Audit Trail & Self-Approval Guard:** Because no evidence-review endpoint exists yet, there is no server-side enforcement preventing a user from approving their own submission (`soil_test.field.farmer_id != current_reviewer.id`), nor any handler populating `evidence_reviewer_id`, `evidence_review_date`, or `rejection_reason`.

---

## 4. Workflow & Dataset-Integrity Findings

- **Workflow State Machine (`DRAFT -> SUBMITTED -> UNDER_REVIEW -> APPROVED / REJECTED`):** Not yet implemented in API routers. Currently `SoilTest` creation defaults to `user_entered_unverified` with `evidence_review_status = NULL`.
- **Dataset Protection:**
  - Offline validation (`ml/validate_paired_soil_dataset.py`) and hybrid evaluation (`ml/evaluate_hybrid_fusion.py`) **strictly require** `verification_status == "laboratory_verified"` AND `evidence_review_status == "EVIDENCE_APPROVED"` (with non-empty `lab_report_id`, `lab_evidence_ref`, `evidence_reviewer`, and valid `evidence_review_date`), blocking unverified and rejected rows.
  - **Gap:** No database-to-CSV verified export script (`scripts/export_verified_paired_dataset.py`) exists yet to export approved PostgreSQL records while excluding `DRAFT`/`SUBMITTED`/`REJECTED`/`user_entered_unverified` rows.

---

## 5. Gap Analysis Table

| Requirement | Current Implementation | Gap | Priority |
|---|---|---|---|
| PDF & JPEG/PNG lab report upload + magic-byte/size validation | JPEG/PNG soil-photo validation only (`image_validation.py`) | Add PDF (`%PDF-`) + JPEG/PNG evidence validator (`<= 10 MB`) | **Security-Critical (P0)** |
| Private evidence storage & IDOR-protected download | `storage.py` saves soil photos; no static `/uploads` mount | Add `save_evidence()` + authenticated `GET /api/soil-tests/{id}/evidence` | **Security-Critical (P0)** |
| Server-side `get_current_reviewer` + anti-self-approval guard | `Farmer.is_reviewer` exists; only `get_current_farmer` implemented | Add `get_current_reviewer` (`403` if `!is_reviewer`) + `farmer_id != reviewer.id` | **Security-Critical (P0)** |
| State machine (`DRAFT -> SUBMITTED -> UNDER_REVIEW -> APPROVED/REJECTED`) | DB columns exist; no router transitions | Enforce valid transitions & promote `laboratory_verified` only on `APPROVED` | **Security-Critical (P0)** |
| `SoilSample` CRUD & `sample_id` / `lab_report_id` linkage | `soil_samples` table exists; no router endpoints | Add `POST /api/fields/{id}/soil-samples` & link images/tests | **Mandatory (P1)** |
| Upload-time SHA-256 & duplicate report/image detection | DB indexes (`uq_soil_images_sha256`) exist; not wired in routers | Compute SHA-256 on image & evidence uploads; return `409` on duplicates | **Mandatory (P1)** |
| Verified-only PostgreSQL dataset exporter | Offline CSV validator only (`validate_paired_soil_dataset.py`) | Add `export_verified_paired_dataset.py` filtering `APPROVED` + `laboratory_verified` | **Mandatory (P1)** |
| Audit log history table for multiple review attempts | Single `evidence_review_status` / `rejection_reason` on `SoilTest` | Optional append-only `evidence_audit_log` table | **Optional (P2)** |

---

## 6. Recommended Phased Implementation Plan

1. **Phase E7.5.2 (Evidence Upload & Validation):** Add `app/services/evidence_validation.py` (magic-byte `%PDF-`/JPEG/PNG check, size limit, SHA-256), private `storage.save_evidence()`, and `POST /api/soil-tests/{id}/evidence` + `GET /api/soil-tests/{id}/evidence`.
2. **Phase E7.5.3 (Reviewer Auth & Workflow):** Add `get_current_reviewer` in `app/services/auth.py` and `POST /api/soil-tests/{id}/review-evidence` enforcing `is_reviewer == True`, `field.farmer_id != reviewer.id`, non-null `lab_report_id` & `lab_evidence_ref`, and `APPROVED -> laboratory_verified` / `REJECTED -> rejection_reason`.
3. **Phase E7.5.4 (`SoilSample` API & Image Hashing):** Add `POST /api/fields/{id}/soil-samples`, wire `image_sha256` & `image_dhash` in `app/routers/images.py`, and add `scripts/export_verified_paired_dataset.py`.
4. **Tests:** Cover non-reviewer `403`, self-approval `403`, missing-evidence `422`, invalid-PDF `422`, duplicate-SHA `409`, and verified-only export filtering.

