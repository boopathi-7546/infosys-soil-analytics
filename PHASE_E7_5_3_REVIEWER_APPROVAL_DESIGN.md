# Phase E7.5.3 – Reviewer Authorization and Evidence Approval Design

**Status:** Design Only (Read-Only — No Code, Database, Migration, Dataset, or Checkpoint Changes Made)  
**Prerequisites Completed:** Phase E7.5.2.2 (`PHASE_E7_5_2_2_FINAL_VERIFICATION_AUDIT.md` — PASS)

---

## 1. Current Architecture Assessment

- **Authentication (`app/services/auth.py`):** `get_current_farmer` extracts and validates JWT Bearer tokens (or `?token=`), returning an active `Farmer` or raising `401 Unauthorized`. No `get_current_reviewer` dependency exists yet.
- **Reviewer Privilege Flag (`app/models.py`, `app/schemas.py`, `app/routers/auth.py`):** `Farmer.is_reviewer` (`BOOLEAN NOT NULL DEFAULT FALSE`) exists in PostgreSQL `soildb` and is exposed read-only in `FarmerOut`. Registration/login/update schemas do not accept `is_reviewer`, preventing self-assignment.
- **Evidence Storage & Metadata (`app/models.py`, `app/routers/soil_tests.py`, `app/services/storage.py`):**
  - `SoilTest` already holds `lab_report_id`, `lab_evidence_ref`, `laboratory_name`, `evidence_review_status`, `evidence_reviewer_id`, `evidence_review_date`, `rejection_reason`, `evidence_sha256`, `evidence_content_type`, `evidence_size_bytes`, `evidence_submitted_by_farmer_id`, and `evidence_submitted_at`.
  - Uploading evidence hardcodes `evidence_review_status = "PENDING_EVIDENCE_REVIEW"` and `verification_status = "user_entered_unverified"`.
  - **Read-access gap for reviewers:** `GET /soil-tests/{test_id}/evidence` and `GET /soil-tests/{test_id}/evidence/file` currently enforce `_get_farmer_soil_test_or_404` (owner-only), which would block an independent reviewer from inspecting the evidence file before approving/rejecting.
- **Dataset Validator (`ml/validate_paired_soil_dataset.py`):** Requires `verification_status == "laboratory_verified"`, `evidence_review_status == "EVIDENCE_APPROVED"`, non-empty `evidence_reviewer`, and valid `evidence_review_date` before counting a paired sample as `evidence_approved`.

---

## 2. Reviewer Authorization Design

### `get_current_reviewer` Dependency (`app/services/auth.py`)
```python
def get_current_reviewer(
    current_farmer: Farmer = Depends(get_current_farmer),
) -> Farmer:
    if not bool(current_farmer.is_reviewer):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Reviewer privileges are required to perform this action.",
        )
    return current_farmer
```
- **Missing / invalid / expired JWT:** `get_current_farmer` raises `401 Unauthorized`.
- **Authenticated non-reviewer farmer:** Raises `403 Forbidden`.
- **Privilege provisioning:** `Farmer.is_reviewer` may only be granted via trusted server-side admin/CLI provisioning (never via public API registration or profile update).

---

## 3. Anti-Self-Approval Enforcement

- **Server-side check on both approve and reject endpoints:**
  1. Require `obj.evidence_submitted_by_farmer_id is not None` (`409 Conflict` / `422` if missing on legacy unmigrated records).
  2. Reject with `403 Forbidden` if `obj.evidence_submitted_by_farmer_id == reviewer.id` ("Reviewers cannot approve or reject evidence they submitted.").
  3. **Defense-in-depth:** Also reject with `403 Forbidden` if `obj.field and obj.field.farmer_id == reviewer.id` so a reviewer cannot approve evidence on their own field even if uploaded on their behalf.

---

## 4. Approval & Rejection API Design

### Endpoints
- `POST /soil-tests/{test_id}/evidence/approve` (`200 OK`, returns `EvidenceReviewOut`)
- `POST /soil-tests/{test_id}/evidence/reject` (`200 OK`, body `EvidenceRejectIn(rejection_reason: str)` with `min_length=5, max_length=500`, returns `EvidenceReviewOut`)
- **Reviewer inspection support:** Update `GET /soil-tests/{test_id}/evidence` and `GET /soil-tests/{test_id}/evidence/file` (or add reviewer read access) so `current_farmer.is_reviewer` allows reading evidence for review, while non-owner non-reviewer farmers still receive `404`. Optionally expose `GET /reviewer/evidence/pending` (`get_current_reviewer`) listing pending `SoilTest`s excluding `evidence_submitted_by_farmer_id == reviewer.id`.

### `POST /soil-tests/{test_id}/evidence/approve` Validation Sequence
1. Authenticate via `get_current_reviewer` (`401` if unauth, `403` if not reviewer).
2. Lock `SoilTest` row with `SELECT ... FOR UPDATE` (on non-SQLite) + `.execution_options(populate_existing=True)` (`404` if not found).
3. Verify evidence exists: `obj.lab_evidence_ref` is non-empty (`404` if no evidence attached).
4. Verify evidence metadata exists: `obj.evidence_sha256`, `obj.lab_report_id`, `obj.laboratory_name`, `obj.evidence_submitted_by_farmer_id` are all populated (`422` / `409` if incomplete).
5. Enforce anti-self-approval: `reviewer.id != obj.evidence_submitted_by_farmer_id` and `reviewer.id != obj.field.farmer_id` (`403` otherwise).
6. Verify pending state: `normalize_evidence_review_status(obj.evidence_review_status) == "PENDING_EVIDENCE_REVIEW"` (`409` if already `EVIDENCE_APPROVED` or `EVIDENCE_REJECTED`).
7. Verify file exists and is readable: `raw = storage.read_evidence(obj.lab_evidence_ref)` (`404` / `409` if missing/unreadable).
8. Verify SHA-256 integrity: `hashlib.sha256(raw).hexdigest() == obj.evidence_sha256` (`409` if file bytes on disk do not match stored digest).
9. Atomically update `SoilTest` + insert `EvidenceReviewEvent` + `db.commit()`.

### `POST /soil-tests/{test_id}/evidence/reject` Validation Sequence
1. Authenticate via `get_current_reviewer` (`401` / `403`).
2. Validate non-blank `rejection_reason` (`422` if blank/too short).
3. Lock `SoilTest` row (`with_for_update` + `populate_existing=True`), verify existence (`404`), evidence attached (`404`), metadata present, anti-self-approval (`403`), and `PENDING_EVIDENCE_REVIEW` status (`409`).
4. Atomically update `SoilTest` (`evidence_review_status = "EVIDENCE_REJECTED"`, `rejection_reason = clean_reason`, `verification_status` never set to `"laboratory_verified"`) + insert `EvidenceReviewEvent` + `db.commit()`.

---

## 5. Audit-History Database Design

### Recommendation: Separate Immutable `evidence_review_events` Table + Latest State on `SoilTest`
Storing only the latest reviewer columns on `SoilTest` (`evidence_reviewer_id`, `evidence_review_date`, `rejection_reason`) overwrites history if a record is ever re-reviewed. Adding an append-only `EvidenceReviewEvent` table (`evidence_review_events`) alongside `SoilTest` gives both fast current-state queries and an immutable compliance log:

| Column | Type | Constraint |
| :--- | :--- | :--- |
| `id` | `INTEGER` | `PRIMARY KEY` |
| `soil_test_id` | `INTEGER` | `FOREIGN KEY (soil_tests.id) ON DELETE CASCADE`, `NOT NULL`, `INDEX` |
| `reviewer_id` | `INTEGER` | `FOREIGN KEY (farmers.id) ON DELETE SET NULL`, `NULLABLE`, `INDEX` |
| `evidence_sha256` | `VARCHAR(64)` | `NOT NULL` |
| `lab_evidence_ref` | `VARCHAR(500)` | `NOT NULL` |
| `decision` | `VARCHAR(40)` | `NOT NULL` (`EVIDENCE_APPROVED` \| `EVIDENCE_REJECTED`) |
| `rejection_reason` | `VARCHAR(500)` | `NULLABLE` |
| `reviewed_at` | `TIMESTAMP WITH TIME ZONE` | `NOT NULL`, `server_default=func.now()` |

Both `SoilTest` update and `EvidenceReviewEvent` insert execute in a single `db.commit()`.

---

## 6. Verification & Evidence Status Transition Diagram

```text
[SoilTest Created]
  verification_status    = user_entered_unverified | field_sensor_estimate
  evidence_review_status = NULL
          │
          ▼  POST /soil-tests/{id}/evidence (owner farmer)
[Evidence Attached]
  verification_status    = user_entered_unverified
  evidence_review_status = PENDING_EVIDENCE_REVIEW
          │
          ├──── POST .../evidence/approve (independent reviewer; SHA-256 verified) ───►
          │       verification_status    = laboratory_verified
          │       evidence_review_status = EVIDENCE_APPROVED
          │       evidence_reviewer_id   = reviewer.id
          │       evidence_review_date   = UTC now
          │
          └──── POST .../evidence/reject (independent reviewer; reason required) ─────►
                  verification_status    = user_entered_unverified (NEVER laboratory_verified)
                  evidence_review_status = EVIDENCE_REJECTED
                  evidence_reviewer_id   = reviewer.id
                  evidence_review_date   = UTC now
                  rejection_reason       = <non-empty reason>
```

Clients can never set `verification_status="laboratory_verified"`, `evidence_review_status`, `evidence_reviewer_id`, or `evidence_review_date` through any farmer-facing endpoint.

---

## 7. Security & IDOR Considerations

- **Role isolation:** `get_current_reviewer` strictly enforces `Farmer.is_reviewer == True` (`403`).
- **Owner isolation:** Ordinary farmers (`is_reviewer == False`) remain restricted to their own fields/tests (`404` on others).
- **Anti-tampering:** Request bodies for approve/reject do not accept `verification_status`, `evidence_review_status`, `reviewer_id`, or `review_date`.
- **Binary integrity check on approval:** Re-hashing disk bytes at approval time detects post-upload file tampering or disk corruption before promoting `verification_status` to `laboratory_verified`.
- **Dataset compatibility:** Approval populates `verification_status="laboratory_verified"`, `evidence_review_status="EVIDENCE_APPROVED"`, `evidence_reviewer_id`, and `evidence_review_date` — matching `ml/validate_paired_soil_dataset.py` without weakening any validator rule.

---

## 8. Migration Requirements

- **Additive migration (`scripts/migrate_add_evidence_review_events.py`):**
  - Creates `evidence_review_events` table and `ix_evidence_review_events_soil_test_id`, `ix_evidence_review_events_reviewer_id`.
  - Zero changes to existing tables or rows (`soil_tests` already has all required columns from Phase E7.3 and E7.5.2.2).
- **Rollback script (`scripts/rollback_evidence_review_events.py`):**
  - Drops `evidence_review_events` and its indexes without affecting pre-existing tables or rows.

---

## 9. Test Plan

1. **Authorization tests:** Unauthenticated (`401`), ordinary farmer (`403`), registration with `is_reviewer=true` ignored (`is_reviewer` remains `False`).
2. **Anti-self-approval tests:** Submitter with `is_reviewer=True` attempting to approve or reject own evidence returns `403`; reviewer owning the field returns `403`.
3. **Approval happy path & validator compatibility:** Independent reviewer approves pending evidence -> `verification_status == "laboratory_verified"`, `evidence_review_status == "EVIDENCE_APPROVED"`, `evidence_reviewer_id` & `evidence_review_date` set, `EvidenceReviewEvent` row created.
4. **Approval integrity & state guards:** Missing file (`404`), corrupted/tampered file SHA-256 mismatch (`409`), already approved/rejected (`409`), missing evidence (`404`).
5. **Rejection tests:** Blank/missing `rejection_reason` (`422`), valid rejection sets `EVIDENCE_REJECTED`, preserves `user_entered_unverified` (never `laboratory_verified`), records `EvidenceReviewEvent`.
6. **Concurrent review race (PostgreSQL):** Two reviewers concurrently approving/rejecting the same pending `SoilTest` -> one succeeds (`200`), second returns `409` via `with_for_update()` + `populate_existing=True`, and only one `EvidenceReviewEvent` is recorded.
7. **Reviewer read access + farmer IDOR preservation:** Reviewer can `GET /evidence` and `GET /evidence/file`; unrelated ordinary farmer still receives `404`.

---

## 10. Implementation Sequence & Rollback Strategy

### Sequence
1. Add `EvidenceReviewEvent` model (`app/models.py`) + schemas (`EvidenceRejectIn`, `EvidenceReviewOut`, `EvidenceReviewEventOut` in `app/schemas.py`).
2. Create idempotent `scripts/migrate_add_evidence_review_events.py` and `scripts/rollback_evidence_review_events.py`.
3. Add `get_current_reviewer` (`app/services/auth.py`).
4. Implement `/soil-tests/{test_id}/evidence/approve`, `/reject`, reviewer read access, and `GET /reviewer/evidence/pending` (`app/routers/soil_tests.py`).
5. Add comprehensive unit + PostgreSQL concurrency tests (`tests/test_lab_evidence_review.py`), run `pytest -q`, and execute controlled `soildb` migration after backup.

### Rollback Strategy
- Revert code changes in `app/models.py`, `app/schemas.py`, `app/services/auth.py`, and `app/routers/soil_tests.py`, and run `scripts/rollback_evidence_review_events.py` to drop `evidence_review_events` cleanly without touching pre-existing data.

