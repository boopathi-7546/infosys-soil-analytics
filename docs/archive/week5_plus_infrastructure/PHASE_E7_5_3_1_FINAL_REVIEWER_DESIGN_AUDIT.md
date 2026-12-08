# Phase E7.5.3.1 – Final Reviewer Workflow Design Safety Review

**Audit Type:** Read-Only Pre-Implementation Gate Review  
**Reviewed Document:** `PHASE_E7_5_3_REVIEWER_APPROVAL_DESIGN.md`  
**Final Recommendation:** **PASS WITH MINOR ADDITIONS — Ready for Phase E7.5.3 Implementation** (incorporate the rejected-evidence replacement rule in §6 and the minor warnings below)

---

## 1. Audit Summary Matrix

| # | Area | Classification | Findings |
| :--- | :--- | :--- | :--- |
| 1 | Reviewer authorization (`get_current_reviewer`, 401/403, IDOR) | **PASS** (1 **WARNING**) | Wraps `get_current_farmer` (`401`), enforces `Farmer.is_reviewer` (`403`), registration (`app/routers/auth.py`) cannot self-assign `is_reviewer`, and reviewer read access preserves `404` IDOR isolation for ordinary farmers. **Warning:** Pending review queue must exclude `evidence_submitted_by_farmer_id == reviewer.id` and `field.farmer_id == reviewer.id`. |
| 2 | Anti-self-approval | **PASS** | Both `approve` and `reject` enforce `reviewer.id != obj.evidence_submitted_by_farmer_id` and `reviewer.id != obj.field.farmer_id` (`403`), and reject unattributed legacy uploads (`evidence_submitted_by_farmer_id is None` -> `409`). |
| 3 | Approval & rejection state machine | **PASS** | Only `PENDING_EVIDENCE_REVIEW` can transition (`409` otherwise). Approval checks file existence, readability, and live SHA-256 match against `obj.evidence_sha256`. Rejection requires non-blank `rejection_reason` and never sets `laboratory_verified`. |
| 4 | Concurrent reviewer decisions | **PASS** | `SELECT ... FOR UPDATE` (`with_for_update()` on PostgreSQL) + `.execution_options(populate_existing=True)` serializes simultaneous approve/reject calls; second request sees non-pending status and receives `409`. `SoilTest` update and `EvidenceReviewEvent` insert commit in one transaction. |
| 5 | Audit history (`evidence_review_events`) | **PASS** (1 **WARNING**) | Captures `reviewer_id`, `soil_test_id`, `evidence_sha256`, `lab_evidence_ref`, `decision`, `rejection_reason`, and `reviewed_at` in an append-only table with no update/delete endpoints. **Warning:** `soil_test_id` uses `ON DELETE CASCADE`; if `SoilTest` hard-deletion is ever exposed, soft-deletion should be preferred to retain compliance history. |
| 6 | Rejected evidence replacement | **WARNING (Design Addition Required)** | `PHASE_E7_5_3_REVIEWER_APPROVAL_DESIGN.md` did not specify how `EVIDENCE_REJECTED` reports can be replaced under `uq_soil_tests_evidence_sha256`. Explicit replacement rules are defined in §2 below. |
| 7 | Dataset integrity (`ml/validate_paired_soil_dataset.py`) | **PASS** | Approved records populate `verification_status="laboratory_verified"`, `evidence_review_status="EVIDENCE_APPROVED"`, `evidence_reviewer_id`, and `evidence_review_date`, matching the validator without weakening any gate. |

---

## 2. Rejected Evidence Replacement Design (Required Addition)

Because `uq_soil_tests_evidence_sha256` enforces uniqueness across all non-null `SoilTest.evidence_sha256` values and `EvidenceReviewEvent` preserves historical review records:

1. **When Replacement Is Allowed:**
   - `POST /soil-tests/{test_id}/evidence` allows upload when `obj.lab_evidence_ref is None` **OR** `normalize_evidence_review_status(obj.evidence_review_status) == "EVIDENCE_REJECTED"`.
   - Uploads to `PENDING_EVIDENCE_REVIEW` or `EVIDENCE_APPROVED` remain blocked with `409 Conflict`.
2. **Preventing Spam Resubmission of Identical Rejected Bytes:**
   - `uq_soil_tests_evidence_sha256` and the fast-path `SoilTest.evidence_sha256 == ev.sha256` check remain active, so a farmer **cannot** re-upload the exact same rejected file bytes; they must upload a corrected report with a new SHA-256.
3. **Preserving Historical Review Records:**
   - Do **not** delete or modify existing `EvidenceReviewEvent` rows. Each prior rejection remains permanently recorded with its `evidence_sha256`, `lab_evidence_ref`, `reviewer_id`, `rejection_reason`, and `reviewed_at`.
   - Keep the prior rejected file on disk (or archive it) rather than deleting it, so `EvidenceReviewEvent.lab_evidence_ref` remains auditable.
4. **Resetting `SoilTest` State Atomically on Replacement:**
   - Write the new file to a new unique `<field_id>/<uuid4().hex>.<ext>` path.
   - Inside `with_for_update()` + `populate_existing=True`, update `SoilTest`:
     - `lab_evidence_ref = rel_path`, `evidence_sha256 = ev.sha256`, `evidence_content_type`, `evidence_size_bytes`, `evidence_submitted_by_farmer_id`, `evidence_submitted_at`, `lab_report_id`, `laboratory_name`
     - `evidence_review_status = "PENDING_EVIDENCE_REVIEW"`
     - `verification_status = "user_entered_unverified"` (never `"laboratory_verified"`)
     - Clear latest-decision fields on `SoilTest`: `evidence_reviewer_id = None`, `evidence_review_date = None`, `rejection_reason = None` (historical decision remains in `evidence_review_events`).
   - On failure/rollback, delete **only** the newly written `rel_path` — never the previously committed file.

---

## 3. Critical Findings

**None.**

---

## 4. Final Conclusion

**PASS — Phase E7.5.3 design is ready for implementation**, incorporating the rejected-evidence replacement workflow in §2 and excluding self-submitted/owned tests from the reviewer pending queue.

