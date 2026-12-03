# Paired Soil Dataset Validation Report

- **Source CSV:** `data\templates\paired_soil_collection_template.csv`
- **Images Directory:** `data\paired_images`
- **Training Gate Status:** **BLOCKED (insufficient evidence-approved pairs)** (`0 / 50` required)
- **Observed Verified NPK Units:** `None`
- **Observed Verified Testing Methods:** `None`

## Summary Counts

| Metric | Count |
|---|---:|
| Total records | 1 |
| Structurally valid records (`VALID_VERIFIED + VALID_UNVERIFIED`) | 0 |
| Laboratory-verified records (`VALID_VERIFIED`) | 0 |
| Evidence-approved (`EVIDENCE_APPROVED` + reviewer) | 0 |
| Evidence pending (`PENDING_EVIDENCE_REVIEW`) | 0 |
| Evidence rejected (`EVIDENCE_REJECTED`) | 0 |
| Unverified records (`VALID_UNVERIFIED`) | 0 |
| Incomplete records (`INCOMPLETE`) | 1 |
| Invalid records (`INVALID`) | 0 |
| Duplicate records (`DUPLICATE`) | 0 |
| Missing images | 1 |
| Duplicate sample IDs | 0 |
| Invalid measurements | 0 |
| Missing laboratory metadata | 0 |
| Missing verification evidence (`lab_report_id` / `lab_evidence_ref`) | 0 |
| Unsupported / within-row mixed units | 0 |
| Image-to-lab / linkage mismatches | 0 |
| Distinct approved fields | 0 |
| **Eligible training pairs** | **0** |

## Rejection & Audit Reasons

- `evidence_review_pending`: 1
- `missing_image_file`: 1
