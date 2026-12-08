# Phase E6 — Indian Paired Soil Collection Infrastructure Readiness Audit

**Branch:** `main` (`HEAD b64b2aa`)  
**Date:** 2026-12-05  
**Reference Protocol:** [`PHASE_E5_INDIAN_PAIRED_SOIL_COLLECTION_PROTOCOL.md`](PHASE_E5_INDIAN_PAIRED_SOIL_COLLECTION_PROTOCOL.md)  
**Mode:** Strictly read-only audit (no DB, code, template, checkpoint, or Git changes).  
**Final Readiness Verdict:** **PARTIALLY READY** *(Strong CSV-side validation exists in `ml/validate_paired_soil_dataset.py`, and DB/API supports basic field-level `soil_images.soil_test_id` linking; however, **mandatory** gaps in sample identity, server-side lab-evidence gating, and image deduplication block safe production collection).*

---

## 1. Current Architecture & Database Relationship Findings

- **ORM & PostgreSQL (`app/models.py`, `soildb`):**
  - `Farmer` (`1:N`) -> `Field` (`1:N`) -> `SoilTest` & `SoilImage` & `AnalysisResult`.
  - `SoilImage.soil_test_id` is a nullable `ForeignKey("soil_tests.id", ondelete="SET NULL")` (`N:1`, allowing multiple images per `SoilTest`, while `POST /api/fields/{field_id}/soil-tests` enforces `1:1` pairing if `paired_image.soil_test_id is not None` -> `HTTP 409`).
- **Ambiguities & Missing Identity Keys:**
  - **No `sample_id` or `collection_linkage_id`** exists on `SoilImage` or `SoilTest` in PostgreSQL.
  - **No `farm_id`** exists on `Field` (only `farmer_id`, `name`, `location`; multiple fields of one farm cannot be grouped by `farm_id` if registered under separate accounts or fields).
  - **No `photo_capture_stage`**, `camera_device`, `lighting_condition`, `color_card_present`, or `scale_ref_present` on `SoilImage`.

---

## 2. Laboratory Evidence Verification Findings (Critical Gap)

- **Self-Certification Risk (`app/schemas.py#L105-L109`, `app/routers/soil_tests.py#L264-L265`):**
  - `SoilTestIn` allows any authenticated farmer to submit `verification_status: "laboratory_verified"` directly via `POST /api/fields/{field_id}/soil-tests` **without** providing `lab_report_id`, `lab_evidence_ref`, `laboratory_name`, or reviewer approval.
  - Consequently, **user-entered measurements can be marked `laboratory_verified` in PostgreSQL** unless the offline CSV validator (`ml/validate_paired_soil_dataset.py`) is used with explicit evidence files.
- **Missing DB Columns on `SoilTest`:** `lab_report_id`, `lab_evidence_ref`, `laboratory_name`, `evidence_review_status`, `evidence_reviewer`, `evidence_review_date`, per-assay method columns (`n_method`, `p_method`, `k_method`, `ph_method`, `oc_method`, `moisture_method`), and `organic_carbon` (note `soil_tests.py#L120` reads `getattr(obj, "organic_carbon", None)`, which is absent from `SoilTest`).

---

## 3. Image Integrity & Duplicate Detection Findings

- **Storage (`app/services/storage.py`, `app/routers/images.py`):**
  - `validate_and_normalize()` checks `image/jpeg` / `image/png`, dimensions (`100–1600 px`), decompression-bomb guard (`50 MP`), and Laplacian blur score (`BLUR_THRESHOLD = 60.0`).
  - `storage.save_image()` writes `uploads/<field_id>/<uuid>.jpg` (re-encoded/normalized), preserving `original_filename`, `original_format`, `size_bytes`, `width`, `height`, `blur_score`.
- **Gaps:**
  - **No SHA-256 hash** or **perceptual dHash** is computed or stored on `SoilImage`.
  - **No duplicate or near-duplicate rejection** exists on image upload (unlike `scripts/prepare_dataset.py`, which now deduplicates offline).

---

## 4. Data Quality & Validation Coverage

| Check | Offline CSV Validator (`ml/validate_paired_soil_dataset.py`) | Live FastAPI API (`SoilTestIn` / `images.py`) |
|---|---|---|
| Missing `sample_id` / `collection_linkage_id` | **Blocked** (`INVALID`/`INCOMPLETE`) | **Not checked** (columns absent in DB) |
| Invalid NPK units | **Enforced** (`kg/ha`, `mg/kg`, `ppm`) | **Enforced** (`Literal["kg/ha", "mg/kg", "ppm"]`) |
| Invalid `ph` range | **Enforced** (`0–14`) | **Enforced** (`ge=0, le=14`) |
| Missing `testing_method` | **Blocked** | **Optional (`None` allowed)** |
| Unverified -> Verified promotion | **Blocked** (requires `evidence_review_status == EVIDENCE_APPROVED` + `lab_report_id` + `lab_evidence_ref`) | **Vulnerable** (client can pass `verification_status="laboratory_verified"`) |
| Duplicate physical samples / images | **Checked** (`sample_id` & `image_filename` uniqueness) | **Not checked** (no SHA-256/dHash/sample_id) |

---

## 5. Gap Analysis Table

| Requirement | Current Support | Status | Gap | Priority |
|---|---|---|---|---|
| Unique `sample_id` & `collection_linkage_id` | In CSV template & validator only | **MISSING** (in DB/API) | Add `sample_id` (unique) & `collection_linkage_id` to `SoilTest` & `SoilImage` | **Mandatory** |
| `farm_id` & geographic hierarchy (`village/district/state`) | `Field` has `farmer_id`, `location` text | **PARTIALLY READY** | Add `farm_id`, `village`, `district`, `state`, `latitude`, `longitude` | **Mandatory** |
| Multi-photo per physical sample | `SoilImage.soil_test_id` FK allows N:1; `create_soil_test` restricts 1:1 | **PARTIALLY READY** | Support `sample_id` grouping & `photo_capture_stage` on `SoilImage` | **Mandatory** |
| Lab evidence fields & review gate | Offline CSV validator only | **MISSING** (in DB/API) | Force `POST /soil-tests` to `user_entered_unverified`; add admin/reviewer approval endpoint & evidence columns | **Mandatory** |
| Per-assay methods (`n_method`, `p_method`, `ph_method`, `oc_method`, `moisture_method`) | Single `testing_method` string | **PARTIALLY READY** | Split into explicit method columns + `organic_carbon` | **Mandatory** |
| Image SHA-256 & perceptual dHash dedup on upload | Offline `prepare_dataset.py` only | **MISSING** (in DB/API) | Compute & store `image_sha256` & `image_dhash` in `SoilImage`; flag/reject duplicates | **Mandatory** |
| Sample collection date & depth | `SoilTest.sample_collected_at`, `sample_depth_cm` | **READY** | Already present on `SoilTest` | — |
| NPK unit & `ph` range validation | `SoilTestIn` + CSV validator | **READY** | Already enforced | — |
| Camera/lighting/color-card/scale metadata | Not recorded | **MISSING** | Add optional capture metadata columns to template & `SoilImage` | **Optional** |
| Consent ID & automated export endpoint | Not implemented | **MISSING** | Add `consent_id` & verified-only dataset export script/endpoint | **Optional** (Mandatory before external sharing) |

---

## 6. Recommended Phased Implementation Plan (Not Implemented)

1. **CSV Template v2 (`data/templates/paired_soil_collection_template_v2.csv` + `ml/validate_paired_soil_dataset.py`):**
   - Add `farm_id`, `village`, `district`, `state`, `crop_type`, `crop_stage`, `n_method`, `p_method`, `k_method`, `ph_method`, `oc_method`, `moisture_method`, `organic_carbon_pct`, `image_sha256`, `consent_id`, and camera/lighting flags. Keep v1 template intact for backward compatibility.
2. **Additive Database Schema Migration (`app/models.py` + `scripts/migrate_add_paired_collection_v2.py`):**
   - Add nullable columns (zero data loss on existing 139 rows) to `fields`, `soil_images`, and `soil_tests`, plus unique/non-unique indexes on `sample_id`, `collection_linkage_id`, and `image_sha256`.
3. **API & Validation Hardening (`app/schemas.py`, `app/routers/soil_tests.py`, `app/routers/images.py`):**
   - Remove `laboratory_verified` from client-writable `SoilTestIn.verification_status` (default/force `user_entered_unverified` or `field_sensor_estimate`).
   - Require `sample_depth_cm` and assay methods for `pending_lab_verification` submissions.
4. **Evidence Upload & Approval Workflow (`app/routers/soil_tests.py` or new `app/routers/evidence.py`):**
   - Add authenticated lab-report PDF/image upload (`lab_evidence_ref`) and a privileged/reviewer-only approval endpoint setting `evidence_review_status = "EVIDENCE_APPROVED"` -> `verification_status = "laboratory_verified"`.
5. **Image Hashing & Duplicate Detection (`app/services/storage.py`, `app/routers/images.py`):**
   - Compute `image_sha256` and 64-bit `image_dhash` in `validate_and_normalize()` / `save_image()`; reject or warn on intra-field/cross-field duplicate uploads (`HTTP 409` or warning flag).
6. **Verified Dataset Export (`scripts/export_verified_paired_dataset.py`):**
   - Export **only** `verification_status == "laboratory_verified"` AND `evidence_review_status == "EVIDENCE_APPROVED"` records with `image_sha256` into `data/paired_images/` + manifest CSV, never exporting unverified user rows.
7. **Leakage-Safe Dataset Preparation (`ml/train_fusion_model.py`):**
   - Group `StratifiedGroupKFold` strictly by `farm_id` (fallback `field_id`), enforce `0` cross-split SHA-256/dHash overlap, and test all migrations/endpoints in `tests/test_ml_data_collection.py`.

---

## 7. Security & Privacy Considerations

- **Role Separation:** Farmers must never be able to self-approve `laboratory_verified` status; reviewer/admin RBAC (`is_reviewer` flag or separate admin token) is required.
- **PII & Coordinate Protection:** Never store farmer names/phones in ML exports; restrict raw lab PDFs (`lab_evidence_ref`) via authenticated IDOR-protected endpoints (never static mounts) and obfuscate GPS coordinates in public exports.

---

## 8. Final Readiness Verdict

**PARTIALLY READY** — The offline CSV validator (`ml/validate_paired_soil_dataset.py`) is production-grade for curating external collection CSVs, but the **live FastAPI + PostgreSQL application is NOT yet ready** to serve as the primary verified collection system until:
1. Self-certification of `laboratory_verified` in `SoilTestIn` is blocked,
2. `sample_id` / `collection_linkage_id` / `farm_id` / evidence columns are added, and
3. Upload-time SHA-256 & perceptual dHash deduplication is implemented.

